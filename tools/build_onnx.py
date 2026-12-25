#!/usr/bin/env python3
"""Build ONNX MobileNetV2 graph from a weights dict (same architecture as
best_model.h5 backbone). Used for: ImageNet feature extractor (head=None)
and the retrained 15-class model (head = Dense128 relu + Dense15 softmax).

Input contract: float32 NCHW, pixels/255 in [0,1]. MobileNetV2
preprocess_input scaling to [-1,1] is done by explicit Mul/Sub nodes at the
graph start (folding into Conv1 would be wrong at SAME-padding borders), so
browser preprocessing stays resize + /255.
"""
import json

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


class GraphBuilder:
    def __init__(self, mode="fp16"):
        self.mode = mode
        self.nodes = []
        self.initializers = []

    def add_initializer(self, name, arr):
        self.initializers.append(numpy_helper.from_array(
            np.ascontiguousarray(arr), name=name))
        return name

    def weight(self, name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if self.mode == "fp32":
            return self.add_initializer(name, arr)
        stored = self.add_initializer(name + "_fp16", arr.astype(np.float16))
        self.nodes.append(helper.make_node(
            "Cast", [stored], [name], name=name + "_cast", to=TensorProto.FLOAT))
        return name

    def node(self, op, inputs, outputs, name=None, **attrs):
        self.nodes.append(helper.make_node(
            op, inputs, outputs, name=name or outputs[0], **attrs))
        return outputs[0]


def fold_bn(kernel_oihw, bn, eps=0.001):
    gamma, beta = bn["gamma"], bn["beta"]
    mean, var = bn["moving_mean"], bn["moving_variance"]
    scale = gamma / np.sqrt(var + eps)
    folded = kernel_oihw * scale.reshape(-1, 1, 1, 1)
    bias = beta - mean * scale
    return folded.astype(np.float32), bias.astype(np.float32)


def backbone_layers(h5_path="best_model.h5"):
    f = h5py.File(h5_path, "r")
    cfg = json.loads(f.attrs["model_config"])
    return cfg["config"]["layers"][1]["config"]["layers"]


def build(weights, head, out_path, mode="fp16", dynamic_batch=False,
          fold_input_scale=True):
    """weights: {layer:{kernel/depthwise_kernel/gamma/beta/moving_mean/
    moving_variance}}. head: None (feature extractor, output 'features'
    [N,1280]) or {'dense_kernel':(1280,128),'dense_bias':(128,),
    'out_kernel':(128,C),'out_bias':(C,)} output 'probabilities' [N,C]."""
    backbone = backbone_layers()
    g = GraphBuilder(mode)
    clip_min = g.add_initializer("clip_min", np.array(0.0, dtype=np.float32))
    clip_max = g.add_initializer("clip_max", np.array(6.0, dtype=np.float32))
    tensor = {"input_1": "input"}
    if fold_input_scale:
        two = g.add_initializer("input_scale", np.array(2.0, dtype=np.float32))
        one = g.add_initializer("input_shift", np.array(1.0, dtype=np.float32))
        g.node("Mul", ["input", two], ["input_x2"], name="preprocess_mul")
        g.node("Sub", ["input_x2", one], ["input_scaled"], name="preprocess_sub")
        tensor["input_1"] = "input_scaled"
    bn_for_conv, skip = {}, set()
    for i, layer in enumerate(backbone):
        if layer["class_name"] in ("Conv2D", "DepthwiseConv2D"):
            nxt = backbone[i + 1] if i + 1 < len(backbone) else None
            if nxt and nxt["class_name"] == "BatchNormalization":
                bn_for_conv[layer["config"]["name"]] = nxt["config"]["name"]
                skip.add(nxt["config"]["name"])
    for layer in backbone:
        cls, c = layer["class_name"], layer["config"]
        name = c["name"]
        if cls == "InputLayer" or name in skip:
            if name in skip:
                tensor[name] = tensor[layer["inbound_nodes"][0][0][0]]
            continue
        inbound = [tensor[n[0]] for n in layer["inbound_nodes"][0]]
        src = inbound[0]
        if cls in ("Conv2D", "DepthwiseConv2D"):
            w = weights[name]
            if cls == "Conv2D":
                kernel = np.transpose(w["kernel"], (3, 2, 0, 1))
                group = 1
            else:
                kernel = np.transpose(w["depthwise_kernel"], (2, 3, 0, 1))
                group = kernel.shape[0]
            bias = np.zeros(kernel.shape[0], dtype=np.float32)
            if name in bn_for_conv:
                kernel, bias = fold_bn(kernel, weights[bn_for_conv[name]])
            k_name = g.weight(name + "_kernel", kernel)
            b_name = g.weight(name + "_bias", bias)
            kh, kw = c["kernel_size"]
            sh, sw = c["strides"]
            if c["padding"] == "same":
                pads = [0, 0, 0, 0] if kh == 1 else (
                    [1, 1, 1, 1] if sh == 1 else [0, 0, 1, 1])
            else:
                pads = [0, 0, 0, 0]
            out = name + "_out"
            g.node("Conv", [src, k_name, b_name], [out], name=name,
                   kernel_shape=[kh, kw], strides=[sh, sw], pads=pads,
                   group=group)
            tensor[name] = out
            if name in bn_for_conv:
                tensor[bn_for_conv[name]] = out
        elif cls == "ReLU":
            out = name + "_out"
            g.node("Clip", [src, clip_min, clip_max], [out], name=name)
            tensor[name] = out
        elif cls == "ZeroPadding2D":
            (top, bottom), (left, right) = c["padding"]
            pads = g.add_initializer(
                name + "_pads",
                np.array([0, 0, top, left, 0, 0, bottom, right], dtype=np.int64))
            out = name + "_out"
            g.node("Pad", [src, pads], [out], name=name, mode="constant")
            tensor[name] = out
        elif cls == "Add":
            out = name + "_out"
            g.node("Add", inbound, [out], name=name)
            tensor[name] = out
        else:
            raise ValueError(f"Unsupported layer {cls} ({name})")
    x = tensor[backbone[-1]["config"]["name"]]
    g.node("GlobalAveragePool", [x], ["gap_out"], name="global_average_pooling2d")
    g.node("Flatten", ["gap_out"], ["flat_out"], name="flatten", axis=1)
    batch = "batch" if dynamic_batch else 1
    if head is None:
        # Rename flat_out -> features via Identity for a clear contract.
        g.node("Identity", ["flat_out"], ["features"], name="features_out")
        outputs = [helper.make_tensor_value_info(
            "features", TensorProto.FLOAT, [batch, 1280])]
    else:
        # head: single dict, or list of dicts = ensemble of heads whose
        # softmax probabilities are averaged in-graph (shared backbone).
        heads = head if isinstance(head, list) else [head]
        prob_names = []
        for hi, hd in enumerate(heads):
            pre = "" if len(heads) == 1 else f"head{hi}_"
            k = g.weight(pre + "dense_kernel",
                         np.transpose(hd["dense_kernel"], (1, 0)))
            b = g.weight(pre + "dense_bias", hd["dense_bias"])
            g.node("Gemm", ["flat_out", k, b], [pre + "dense_out"],
                   name=pre + "dense", transB=1)
            g.node("Relu", [pre + "dense_out"], [pre + "dense_relu_out"],
                   name=pre + "dense_relu")
            k = g.weight(pre + "dense_1_kernel",
                         np.transpose(hd["out_kernel"], (1, 0)))
            b = g.weight(pre + "dense_1_bias", hd["out_bias"])
            g.node("Gemm", [pre + "dense_relu_out", k, b],
                   [pre + "logits"], name=pre + "dense_1", transB=1)
            out_name = "probabilities" if len(heads) == 1 else pre + "probs"
            g.node("Softmax", [pre + "logits"], [out_name],
                   name=pre + "softmax", axis=1)
            prob_names.append(out_name)
        if len(heads) > 1:
            g.node("Mean", prob_names, ["probabilities"], name="ensemble_mean")
        outputs = [helper.make_tensor_value_info(
            "probabilities", TensorProto.FLOAT,
            [batch, int(heads[0]["out_bias"].shape[0])])]
    graph = helper.make_graph(
        g.nodes, "plant_disease_mobilenetv2",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [batch, 3, 224, 224])],
        outputs, initializer=g.initializers)
    model = helper.make_model(
        graph, producer_name="mobilenetv2-onnx (Priya disease_detection)",
        opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    print(f"wrote {out_path} mode={mode} head={'none' if head is None else 'mlp'}")


def weights_from_npz(path):
    """Keras get_weights order: Conv [kernel], Depthwise [depthwise_kernel],
    BN [gamma, beta, moving_mean, moving_variance]."""
    data = np.load(path)
    weights = {}
    for key in data.files:
        layer, idx = key.rsplit("::", 1)
        weights.setdefault(layer, {})[int(idx)] = data[key]
    out = {}
    for layer, ws in weights.items():
        if len(ws) == 1:
            w = ws[0]
            name = "depthwise_kernel" if (w.ndim == 4 and w.shape[3] == 1
                                          and "depthwise" in layer) else "kernel"
            out[layer] = {name: w}
        elif len(ws) == 4:
            out[layer] = {"gamma": ws[0], "beta": ws[1],
                          "moving_mean": ws[2], "moving_variance": ws[3]}
        else:
            raise ValueError(f"{layer}: {len(ws)} weights")
    return out
