#!/usr/bin/env python3
"""Convert Priya's Keras-2 MobileNetV2 best_model.h5 to ONNX without TensorFlow.

Reads the layer graph from the .h5 `model_config` attribute and the trained
weights from `model_weights/`, folds each BatchNormalization into the
preceding convolution (exact at inference time), and emits an ONNX graph:
  input  float32 [1,3,224,224]  (RGB, pixels/255 -- training preprocessing)
  output float32 [1,17]         (softmax probabilities, legacy 17-label order)

Weight storage modes:
  fp32  -- plain float32 initializers (~9.7 MB)
  fp16  -- float16 initializers + Cast to float32 before use (~4.9 MB)
  int8  -- per-output-channel symmetric int8 kernels + DequantizeLinear,
           float16 biases (~2.5 MB). Smallest; validate before shipping.

This converts the *same trained weights*; it does not retrain or substitute
another model.
"""
import argparse
import json
import sys

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def load_weights(f):
    """Return {layer_name: {weight_name: ndarray}} for backbone + head."""
    weights = {}

    def collect(group, prefix=""):
        for key in group.keys():
            obj = group[key]
            if isinstance(obj, h5py.Group):
                collect(obj, prefix + key + "/")
            else:
                layer = prefix.rstrip("/").split("/")[-1]
                wname = key.split(":")[0]
                weights.setdefault(layer, {})[wname] = obj[()].astype(np.float32)

    collect(f["model_weights"]["mobilenetv2_1.00_224"])
    for head in ("dense", "dense_1"):
        weights[head] = {
            k.split(":")[0]: v[()].astype(np.float32)
            for k, v in f["model_weights"][head][head].items()
        }
    return weights


class GraphBuilder:
    def __init__(self, mode):
        self.mode = mode
        self.nodes = []
        self.initializers = []
        self._counter = 0

    def _name(self, base):
        self._counter += 1
        return f"{base}_{self._counter}"

    def add_initializer(self, name, arr):
        self.initializers.append(numpy_helper.from_array(arr, name=name))
        return name

    def weight(self, name, arr, quantize_axis=None):
        """Store a weight tensor per mode; return graph tensor name (float32)."""
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if self.mode == "fp32":
            return self.add_initializer(name, arr)
        if self.mode == "fp16" or quantize_axis is None:
            stored = self.add_initializer(name + "_fp16", arr.astype(np.float16))
            out = name
            self.nodes.append(helper.make_node(
                "Cast", [stored], [out], name=name + "_cast", to=TensorProto.FLOAT))
            return out
        # int8 per-channel symmetric quantization along quantize_axis.
        axes = tuple(i for i in range(arr.ndim) if i != quantize_axis)
        max_abs = np.max(np.abs(arr), axis=axes)
        max_abs = np.where(max_abs == 0, 1.0, max_abs)
        scale = (max_abs / 127.0).astype(np.float32)
        shape = [1] * arr.ndim
        shape[quantize_axis] = -1
        q = np.round(arr / scale.reshape(shape)).clip(-127, 127).astype(np.int8)
        q_name = self.add_initializer(name + "_int8", q)
        s_name = self.add_initializer(name + "_scale", scale)
        out = name
        self.nodes.append(helper.make_node(
            "DequantizeLinear", [q_name, s_name], [out],
            name=name + "_dequant", axis=quantize_axis))
        return out

    def node(self, op, inputs, outputs, name=None, **attrs):
        self.nodes.append(helper.make_node(op, inputs, outputs, name=name or outputs[0], **attrs))
        return outputs[0]


def fold_bn(kernel_oihw, bn, eps=0.001):
    """Fold BatchNorm (inference) into conv kernel (O,I,H,W) + bias."""
    gamma, beta = bn["gamma"], bn["beta"]
    mean, var = bn["moving_mean"], bn["moving_variance"]
    scale = gamma / np.sqrt(var + eps)
    folded = kernel_oihw * scale.reshape(-1, 1, 1, 1)
    bias = beta - mean * scale
    return folded.astype(np.float32), bias.astype(np.float32)


def convert(h5_path, out_path, mode):
    f = h5py.File(h5_path, "r")
    cfg = json.loads(f.attrs["model_config"])
    assert f.attrs["keras_version"].startswith("2."), f.attrs["keras_version"]
    weights = load_weights(f)
    backbone = cfg["config"]["layers"][1]["config"]["layers"]

    g = GraphBuilder(mode)
    # Clip scalars for ReLU6.
    clip_min = g.add_initializer("clip_min", np.array(0.0, dtype=np.float32))
    clip_max = g.add_initializer("clip_max", np.array(6.0, dtype=np.float32))

    tensor = {}  # layer name -> output tensor name
    tensor["input_1"] = "input"

    # Pre-pair each conv with its following BN layer (if any) for folding.
    bn_for_conv = {}
    skip = set()
    for i, layer in enumerate(backbone):
        if layer["class_name"] in ("Conv2D", "DepthwiseConv2D"):
            nxt = backbone[i + 1] if i + 1 < len(backbone) else None
            if nxt and nxt["class_name"] == "BatchNormalization":
                bn_for_conv[layer["config"]["name"]] = nxt["config"]["name"]
                skip.add(nxt["config"]["name"])

    for layer in backbone:
        cls = layer["class_name"]
        c = layer["config"]
        name = c["name"]
        if cls == "InputLayer" or name in skip:
            if name in skip:
                # BN output == folded conv output; map name to conv tensor.
                prev = layer["inbound_nodes"][0][0][0]
                tensor[name] = tensor[prev]
            continue
        inbound = [tensor[n[0]] for n in layer["inbound_nodes"][0]]
        src = inbound[0]

        if cls in ("Conv2D", "DepthwiseConv2D"):
            w = weights[name]
            if cls == "Conv2D":
                kernel = np.transpose(w["kernel"], (3, 2, 0, 1))  # HWIO->OIHW
                group = 1
            else:
                kernel = np.transpose(w["depthwise_kernel"], (2, 3, 0, 1))
                group = kernel.shape[0]
            bias = np.zeros(kernel.shape[0], dtype=np.float32)
            if name in bn_for_conv:
                kernel, bias = fold_bn(kernel, weights[bn_for_conv[name]])
            k_name = g.weight(name + "_kernel", kernel, quantize_axis=0)
            b_name = g.weight(name + "_bias", bias)
            kh, kw = c["kernel_size"]
            sh, sw = c["strides"]
            if c["padding"] == "same":
                # TF SAME: total pad = max((ceil(in/s)-1)*s + k - in, 0);
                # for this network: k=3,s=1 -> 1/1; k=3,s=2 (224->112) -> 0/1; k=1 -> 0.
                if kh == 1:
                    pads = [0, 0, 0, 0]
                elif sh == 1:
                    pads = [1, 1, 1, 1]
                else:
                    pads = [0, 0, 1, 1]
            else:
                pads = [0, 0, 0, 0]
            out = name + "_out"
            g.node("Conv", [src, k_name, b_name], [out], name=name,
                   kernel_shape=[kh, kw], strides=[sh, sw], pads=pads, group=group)
            tensor[name] = out
            if name in bn_for_conv:
                tensor[bn_for_conv[name]] = out
        elif cls == "ReLU":
            assert c.get("max_value") == 6.0
            out = name + "_out"
            g.node("Clip", [src, clip_min, clip_max], [out], name=name)
            tensor[name] = out
        elif cls == "ZeroPadding2D":
            (top, bottom), (left, right) = c["padding"]
            pads = g.add_initializer(name + "_pads",
                                     np.array([0, 0, top, left, 0, 0, bottom, right],
                                              dtype=np.int64))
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

    # Dense(128, relu): Keras kernel (in, out) -> Gemm weight (out, in).
    w = weights["dense"]
    k = g.weight("dense_kernel", np.transpose(w["kernel"], (1, 0)), quantize_axis=0)
    b = g.weight("dense_bias", w["bias"])
    g.node("Gemm", ["flat_out", k, b], ["dense_out"], name="dense", transB=1)
    g.node("Relu", ["dense_out"], ["dense_relu_out"], name="dense_relu")
    # Dropout is identity at inference.
    w = weights["dense_1"]
    assert w["kernel"].shape == (128, 17), w["kernel"].shape
    k = g.weight("dense_1_kernel", np.transpose(w["kernel"], (1, 0)), quantize_axis=0)
    b = g.weight("dense_1_bias", w["bias"])
    g.node("Gemm", ["dense_relu_out", k, b], ["logits"], name="dense_1", transB=1)
    g.node("Softmax", ["logits"], ["probabilities"], name="softmax", axis=1)

    graph = helper.make_graph(
        g.nodes, "plant_disease_mobilenetv2",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 17])],
        initializer=g.initializers)
    model = helper.make_model(graph, producer_name="h5-to-onnx (Priya disease_detection)",
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    print(f"wrote {out_path} mode={mode}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=["fp32", "fp16", "int8"], default="int8")
    a = ap.parse_args()
    convert(a.h5, a.out, a.mode)
