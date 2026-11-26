import { useRef } from "react";

export default function UploadPanel({
  file,
  previewUrl,
  invert,
  loading,
  onFile,
  onInvert,
  onClassify,
}) {
  const inputRef = useRef(null);

  function handleDrop(event) {
    event.preventDefault();
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) onFile(dropped);
  }

  return (
    <section>
      <p className="section-label">INPUT</p>
      <div
        className="uploader"
        role="button"
        tabIndex={0}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            inputRef.current?.click();
          }
        }}
        onDragOver={(event) => event.preventDefault()}
        onDrop={handleDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".png,.jpg,.jpeg,image/png,image/jpeg"
          onChange={(event) => onFile(event.target.files?.[0])}
          hidden
        />
        <strong>Choose an image</strong>
        <span>or drag and drop</span>
        <small>PNG, JPG or JPEG - 5 MB maximum</small>
      </div>

      <p className="invert-label">Color handling</p>
      <div className="segmented-control" aria-label="Color handling">
        {[
          ["auto", "Auto"],
          ["true", "Invert"],
          ["false", "Don't invert"],
        ].map(([value, label]) => (
          <button
            key={value}
            type="button"
            className={invert === value ? "segment active" : "segment"}
            aria-pressed={invert === value}
            onClick={() => onInvert(value)}
          >
            {label}
          </button>
        ))}
      </div>
      <p className="caption">
        Use for photos with a light background. The model was trained on light
        items on a dark background.
      </p>
      <p className="tip">A single item, centered, on a plain background works best.</p>

      {previewUrl && (
        <div className="image-card">
          <img src={previewUrl} alt="Uploaded original" />
          <div className="image-caption">Original</div>
        </div>
      )}

      <button
        className="classify-button"
        type="button"
        disabled={!file || loading}
        onClick={onClassify}
      >
        {loading ? "Classifying..." : "Classify"}
      </button>
    </section>
  );
}
