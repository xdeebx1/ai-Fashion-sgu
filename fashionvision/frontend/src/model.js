import * as tf from "@tensorflow/tfjs";

export const CLASS_NAMES = [
  "T-shirt/top",
  "Trouser",
  "Pullover",
  "Dress",
  "Coat",
  "Sandal",
  "Shirt",
  "Sneaker",
  "Bag",
  "Ankle boot",
];

let modelPromise;

export function loadFashionModel() {
  if (!modelPromise) {
    modelPromise = tf.loadLayersModel("/model/model.json");
  }
  return modelPromise;
}

function resolveInvertMode(image, mode) {
  if (mode === "true") return true;
  if (mode === "false") return false;

  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(image, 0, 0);

  const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
  const frame = [];
  const frameWidth = Math.min(2, canvas.width);
  const frameHeight = Math.min(2, canvas.height);

  for (let y = 0; y < canvas.height; y += 1) {
    for (let x = 0; x < canvas.width; x += 1) {
      if (
        y < frameHeight ||
        y >= canvas.height - frameHeight ||
        x < frameWidth ||
        x >= canvas.width - frameWidth
      ) {
        const index = (y * canvas.width + x) * 4;
        frame.push(
          Math.round(
            data[index] * 0.299 +
              data[index + 1] * 0.587 +
              data[index + 2] * 0.114,
          ),
        );
      }
    }
  }

  frame.sort((a, b) => a - b);
  return frame[Math.floor(frame.length / 2)] > 127;
}

async function decodeImage(file) {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return image;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function classifyImage(file, invert = "auto") {
  const image = await decodeImage(file);
  const invertApplied = resolveInvertMode(image, invert);

  const squareSize = Math.max(image.naturalWidth, image.naturalHeight);
  const workCanvas = document.createElement("canvas");
  workCanvas.width = squareSize;
  workCanvas.height = squareSize;
  const workContext = workCanvas.getContext("2d", { willReadFrequently: true });
  workContext.fillStyle = "#ffffff";
  workContext.fillRect(0, 0, squareSize, squareSize);

  const originalCanvas = document.createElement("canvas");
  originalCanvas.width = image.naturalWidth;
  originalCanvas.height = image.naturalHeight;
  const originalContext = originalCanvas.getContext("2d", {
    willReadFrequently: true,
  });
  originalContext.drawImage(image, 0, 0);
  const original = originalContext.getImageData(
    0,
    0,
    image.naturalWidth,
    image.naturalHeight,
  ).data;

  const corners = [
    [0, 0],
    [image.naturalWidth - 1, 0],
    [0, image.naturalHeight - 1],
    [image.naturalWidth - 1, image.naturalHeight - 1],
  ];
  const cornerValues = corners.map(([x, y]) => {
    const index = (y * image.naturalWidth + x) * 4;
    return Math.round(
      original[index] * 0.299 +
        original[index + 1] * 0.587 +
        original[index + 2] * 0.114,
    );
  });
  const cornerColor =
    Math.round(cornerValues.reduce((sum, value) => sum + value, 0) / 4);
  workContext.fillStyle = `rgb(${cornerColor}, ${cornerColor}, ${cornerColor})`;
  workContext.fillRect(0, 0, squareSize, squareSize);

  const scale = squareSize / Math.max(image.naturalWidth, image.naturalHeight);
  const pastedWidth = image.naturalWidth * scale;
  const pastedHeight = image.naturalHeight * scale;
  workContext.drawImage(
    image,
    (squareSize - pastedWidth) / 2,
    (squareSize - pastedHeight) / 2,
    pastedWidth,
    pastedHeight,
  );

  const inputCanvas = document.createElement("canvas");
  inputCanvas.width = 28;
  inputCanvas.height = 28;
  const inputContext = inputCanvas.getContext("2d", {
    willReadFrequently: true,
  });
  inputContext.imageSmoothingEnabled = true;
  inputContext.imageSmoothingQuality = "high";
  inputContext.drawImage(workCanvas, 0, 0, 28, 28);

  const pixels = inputContext.getImageData(0, 0, 28, 28).data;
  const grayscale = new Uint8Array(28 * 28);
  for (let i = 0; i < grayscale.length; i += 1) {
    const index = i * 4;
    let value = Math.round(
      pixels[index] * 0.299 +
        pixels[index + 1] * 0.587 +
        pixels[index + 2] * 0.114,
    );
    if (invertApplied) value = 255 - value;
    grayscale[i] = value;
  }

  const previewCanvas = document.createElement("canvas");
  previewCanvas.width = 28;
  previewCanvas.height = 28;
  const previewContext = previewCanvas.getContext("2d");
  const previewImage = previewContext.createImageData(28, 28);
  for (let i = 0; i < grayscale.length; i += 1) {
    previewImage.data[i * 4] = grayscale[i];
    previewImage.data[i * 4 + 1] = grayscale[i];
    previewImage.data[i * 4 + 2] = grayscale[i];
    previewImage.data[i * 4 + 3] = 255;
  }
  previewContext.putImageData(previewImage, 0, 0);

  const tensor = tf.tensor(Array.from(grayscale, (value) => value / 255), [
    1,
    28,
    28,
    1,
  ]);

  try {
    const model = await loadFashionModel();
    const probabilities = Array.from(
      (await model.predict(tensor).data()),
    );
    const topIds = probabilities
      .map((probability, index) => ({ probability, index }))
      .sort((a, b) => b.probability - a.probability)
      .slice(0, 3);
    const best = topIds[0];

    return {
      label: CLASS_NAMES[best.index],
      confidence: best.probability,
      top3: topIds.map(({ index, probability }) => ({
        label: CLASS_NAMES[index],
        probability,
      })),
      probabilities: probabilities.map((probability, index) => ({
        label: CLASS_NAMES[index],
        probability,
      })),
      processed_image_base64: previewCanvas
        .toDataURL("image/png")
        .replace(/^data:image\/png;base64,/, ""),
      invert_applied: invertApplied,
    };
  } finally {
    tensor.dispose();
  }
}
