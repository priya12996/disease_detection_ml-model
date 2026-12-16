// Vercel serverless function: exposes the API_BASE_URL env var to the
// static frontend at runtime, so connecting the backend is just
// "set env var in Vercel -> redeploy" with no code edit.
// Set API_BASE_URL (or VITE_API_BASE_URL) in Vercel project settings to the
// backend origin, e.g. https://<username>-plant-disease-api.hf.space
module.exports = (req, res) => {
  const apiBaseUrl = (
    process.env.API_BASE_URL ||
    process.env.VITE_API_BASE_URL ||
    ""
  ).replace(/\/$/, "");
  res.setHeader("Content-Type", "application/json");
  res.setHeader("Cache-Control", "no-store");
  res.status(200).json({ apiBaseUrl });
};
