const express = require("express");
const multer = require("multer");
const path = require("path");
const fs = require("fs");
const FormData = require("form-data");
const fetch = (...args) => import("node-fetch").then(({ default: f }) => f(...args));

const app = express();
const PORT = process.env.PORT || 3000;
const PYTHON_API = process.env.PYTHON_API || "http://localhost:8000";

const upload = multer({ dest: path.join(__dirname, "uploads") });

app.use(express.static(path.join(__dirname, "public")));
app.use(express.json());

app.get("/api/health", async (req, res) => {
  try {
    const pyResp = await fetch(`${PYTHON_API}/health`);
    const pyData = await pyResp.json();
    res.json({ status: "ok", python: pyData });
  } catch {
    res.json({ status: "ok", python: "unavailable" });
  }
});

app.post("/api/predict", upload.single("image"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "No image uploaded" });
  }
  try {
    const form = new FormData();
    form.append("file", fs.createReadStream(req.file.path), req.file.originalname);
    const pyResp = await fetch(`${PYTHON_API}/predict`, {
      method: "POST",
      body: form,
      headers: form.getHeaders(),
    });
    const result = await pyResp.json();
    fs.unlink(req.file.path, () => {});
    res.json(result);
  } catch (err) {
    fs.unlink(req.file.path, () => {});
    res.status(500).json({ error: "Failed to connect to Python API", details: err.message });
  }
});

app.listen(PORT, () => {
  console.log(`Node.js server running on http://localhost:${PORT}`);
  console.log(`Python API expected at ${PYTHON_API}`);
});
