export default function TopPredictions({ top3 }) {
  return (
    <section className="card">
      <p className="section-label">TOP 3 PREDICTIONS</p>
      <div className="prediction-bars">
        {top3.map((item) => (
          <div className="prediction-row" key={item.label}>
            <span className="prediction-label">{item.label}</span>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{ width: `${item.probability * 100}%` }}
              />
            </div>
            <span className="bar-value">
              {(item.probability * 100).toFixed(1)}%
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}
