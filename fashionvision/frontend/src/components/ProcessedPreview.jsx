export default function ProcessedPreview({ base64 }) {
  return (
    <section className="card processed-card">
      <p className="section-label">WHAT THE MODEL SEES</p>
      {base64 && (
        <img
          className="processed-image"
          src={`data:image/png;base64,${base64}`}
          alt="Processed 28 by 28 grayscale input"
        />
      )}
      <div className="image-caption">28 x 28 grayscale input</div>
    </section>
  );
}
