export default function ResultCard({ result }) {
  const confidence = result.confidence;
  return (
    <section className="card">
      <p className="predicted-name">{result.label}</p>
      <p className="confidence-text">
        Confidence: {(confidence * 100).toFixed(1)}%
      </p>
      <div className="progress-track" aria-label="Prediction confidence">
        <div
          className="progress-fill"
          style={{ width: `${confidence * 100}%` }}
        />
      </div>
    </section>
  );
}
