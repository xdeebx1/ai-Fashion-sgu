import { useEffect, useState } from "react";
import AboutPanel from "./components/AboutPanel";
import ProcessedPreview from "./components/ProcessedPreview";
import ResultCard from "./components/ResultCard";
import TopPredictions from "./components/TopPredictions";
import UploadPanel from "./components/UploadPanel";
import { classifyImage, fetchModelInfo } from "./api";

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [invert, setInvert] = useState("auto");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [modelInfo, setModelInfo] = useState(null);

  useEffect(() => {
    // Fetch model metadata once for the About panel.
    fetchModelInfo()
      .then(setModelInfo)
      .catch(() => setError("Cannot reach the server. Is the backend running on port 8000?"));
  }, []);

  function handleFile(nextFile) {
    if (!nextFile) return;
    setFile(nextFile);
    setResult(null);
    setError("");
    setPreviewUrl(URL.createObjectURL(nextFile));
  }

  async function handleClassify(forceFile = file, forceInvert = invert) {
    if (!forceFile) return;
    setLoading(true);
    setError("");
    try {
      setResult(await classifyImage(forceFile, forceInvert));
    } catch (requestError) {
      setError(
        requestError.message === "Failed to fetch"
          ? "Cannot reach the server. Is the backend running on port 8000?"
          : requestError.message,
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleInvert(nextInvert) {
    setInvert(nextInvert);
    if (file) await handleClassify(file, nextInvert);
  }

  return (
    <div className="app-shell">
      <header className="site-header">
        <h1>FashionVision</h1>
        <p>Clothing image classification with a convolutional neural network trained on Fashion-MNIST.</p>
      </header>

      <main className="main-grid">
        <UploadPanel
          file={file}
          previewUrl={previewUrl}
          invert={invert}
          loading={loading}
          onFile={handleFile}
          onInvert={handleInvert}
          onClassify={() => handleClassify()}
        />

        <section>
          <p className="section-label">RESULT</p>
          {error && <div className="error-card">{error}</div>}
          {!result && !error && (
            <div className="card empty-card">
              Upload an image to see the prediction.
            </div>
          )}
          {result && (
            <>
              <ResultCard result={result} />
              <p className="inversion-status">
                {result.invert_applied
                  ? "Background detected as light: colors inverted automatically"
                  : "Background detected as dark: no inversion"}
              </p>
              <TopPredictions top3={result.top3} />
              <ProcessedPreview base64={result.processed_image_base64} />
              {result.confidence < 0.60 && (
                <div className="low-confidence">
                  Low confidence. Try a clearer image with a plain background.
                </div>
              )}
            </>
          )}
        </section>
      </main>

      <AboutPanel modelInfo={modelInfo} />
      <footer className="footer-note">
        Known limitation: Shirt is the hardest class (F1 0.75); it is often confused
        with T-shirt/top, Coat and Pullover.
      </footer>
    </div>
  );
}
