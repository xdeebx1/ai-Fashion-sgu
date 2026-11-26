// Centralize backend calls so component code stays focused on presentation.
const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://localhost:8000";

export async function fetchModelInfo() {
  const response = await fetch(`${API_BASE_URL}/model-info`);
  if (!response.ok) {
    throw new Error("Cannot load model information.");
  }
  return response.json();
}

export async function classifyImage(file, invert) {
  const form = new FormData();
  form.append("file", file);
  form.append("invert", String(invert));

  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    body: form,
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.detail || "Prediction failed.");
  }
  return payload;
}
