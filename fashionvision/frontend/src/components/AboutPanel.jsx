export default function AboutPanel({ modelInfo }) {
  return (
    <aside className="about-panel">
      <p className="section-label">ABOUT</p>
      {modelInfo ? (
        <>
          <p className="about-row">
            <strong>Dataset</strong>
            <br />
            Fashion-MNIST (60,000 train / 10,000 test)
          </p>
          <p className="about-row">
            <strong>Model</strong>
            <br />
            CNN trained from scratch, 3 conv blocks, 586,986 parameters
          </p>
          <p className="about-row">
            <strong>Test accuracy</strong>
            <br />
            92.00%
          </p>
          <p className="about-row"><strong>Classes</strong></p>
          <ul className="class-list">
            {modelInfo.classes.map((name) => (
              <li key={name}>{name}</li>
            ))}
          </ul>
        </>
      ) : (
        <p className="muted">Loading model information...</p>
      )}
    </aside>
  );
}
