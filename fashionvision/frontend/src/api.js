import { CLASS_NAMES } from "./model";

export { CLASS_NAMES, classifyImage } from "./model";

export async function fetchModelInfo() {
  return {
    dataset: "Fashion-MNIST",
    test_accuracy: 0.92,
    parameters: 586986,
    train_images: 60000,
    test_images: 10000,
    classes: CLASS_NAMES,
  };
}
