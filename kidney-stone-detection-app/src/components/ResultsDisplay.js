import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import './ResultsDisplay.css';

const ResultsDisplay = ({ results, error, loading, imagePreview }) => {
  const [showOverlay, setShowOverlay] = useState(true);
  const [hoveredDetection, setHoveredDetection] = useState(null);
  const canvasRef = useRef(null);
  const imageRef = useRef(null);
  const detections = useMemo(() => results?.results?.detections ?? [], [results]);

  const drawDetections = useCallback(() => {
    const canvas = canvasRef.current;
    const image = imageRef.current;

    if (!canvas || !image) {
      return;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return;
    }

    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!showOverlay) {
      return;
    }

    detections.forEach((detection, index) => {
      const tone = getConfidenceTone(detection.confidence);
      const colors = getToneColors(tone);
      const x = detection.bbox.x1;
      const y = detection.bbox.y1;
      const width = detection.bbox.x2 - detection.bbox.x1;
      const height = detection.bbox.y2 - detection.bbox.y1;
      const isActive = hoveredDetection === index;

      ctx.strokeStyle = colors.stroke;
      ctx.fillStyle = colors.fill;
      ctx.lineWidth = isActive ? 4 : 3;

      if (isActive) {
        ctx.shadowColor = colors.stroke;
        ctx.shadowBlur = 18;
      }

      ctx.fillRect(x, y, width, height);
      ctx.strokeRect(x, y, width, height);
      ctx.shadowBlur = 0;

      const label = `Stone ${String(index + 1).padStart(2, '0')} • ${formatPercent(detection.confidence)}`;
      ctx.font = '600 14px sans-serif';
      const labelWidth = ctx.measureText(label).width + 16;
      const labelX = Math.max(0, Math.min(x, canvas.width - labelWidth));
      const labelY = y > 40 ? y - 34 : y + 8;

      ctx.fillStyle = 'rgba(15, 23, 42, 0.94)';
      ctx.strokeStyle = colors.stroke;
      ctx.lineWidth = 2;
      ctx.fillRect(labelX, labelY, labelWidth, 28);
      ctx.strokeRect(labelX, labelY, labelWidth, 28);
      ctx.fillStyle = colors.stroke;
      ctx.fillText(label, labelX + 8, labelY + 19);
    });
  }, [detections, hoveredDetection, showOverlay]);

  useEffect(() => {
    if (!results || !imagePreview) {
      return;
    }

    const image = imageRef.current;
    if (!image || !image.complete) {
      return;
    }

    drawDetections();
  }, [drawDetections, imagePreview, results]);

  if (loading) {
    return (
      <div className="results-column">
        <section className="card state-card">
          <div className="loading-indicator">
            <span className="loading-spinner" aria-hidden="true" />
            <span>Running model inference</span>
          </div>
          <h2>Analysis in progress</h2>
          <p>The image is being sent to the backend and processed by the detector.</p>
        </section>
      </div>
    );
  }

  if (error) {
    return (
      <div className="results-column">
        <section className="card state-card state-card--error">
          <span className="section-eyebrow">Error</span>
          <h2>Could not complete the analysis</h2>
          <p>{error}</p>
          <ul className="troubleshoot-list">
            <li>Make sure the Flask backend is running on the expected port.</li>
            <li>Check that the selected file is a supported image format.</li>
            <li>Try another image or adjust the confidence threshold.</li>
          </ul>
        </section>
      </div>
    );
  }

  if (!imagePreview) {
    return (
      <div className="results-column">
        <section className="card state-card">
          <span className="section-eyebrow">Results</span>
          <h2>No image selected yet</h2>
          <p>Upload a scan image to review detections, confidence scores, and run metadata.</p>
        </section>
      </div>
    );
  }

  if (!results) {
    return (
      <div className="results-column">
        <section className="card state-card state-card--ready">
          <span className="section-eyebrow">Ready</span>
          <h2>Image loaded</h2>
          <p>
            The preview is ready. Use the controls on the left to set a threshold and run
            inference.
          </p>
        </section>
      </div>
    );
  }

  const hasDetections = results.results.has_kidney_stones;
  const topConfidence = results.results.max_confidence ?? 0;

  return (
    <div className="results-column">
      <section className="card results-card">
        <div className="results-toolbar">
          <div>
            <span className="section-eyebrow">Results</span>
            <h2>Analysis results</h2>
            <p>
              {hasDetections
                ? 'Potential kidney stone detections were returned for this image.'
                : 'No detections were returned above the selected threshold.'}
            </p>
          </div>

          <label className="overlay-toggle">
            <input
              type="checkbox"
              checked={showOverlay}
              onChange={(event) => setShowOverlay(event.target.checked)}
            />
            <span>Show overlay</span>
          </label>
        </div>

        <div className="image-stage">
          <img
            ref={imageRef}
            src={imagePreview}
            alt="Analysis result preview"
            className="analysis-image"
            onLoad={drawDetections}
          />
          <canvas ref={canvasRef} className="analysis-canvas" />
        </div>
      </section>

      <section className="card summary-card">
        <div className="summary-grid">
          <div className="summary-tile">
            <span>Status</span>
            <strong>{hasDetections ? 'Detections found' : 'No detections'}</strong>
            <p>
              {detections.length} candidate{detections.length === 1 ? '' : 's'} returned
            </p>
          </div>

          <div className="summary-tile">
            <span>Top confidence</span>
            <strong>{formatPercent(topConfidence)}</strong>
            <p>Highest score in this run</p>
          </div>

          <div className="summary-tile">
            <span>Threshold</span>
            <strong>{formatPercent(results.model_info.confidence_threshold)}</strong>
            <p>Applied on the backend</p>
          </div>

          <div className="summary-tile">
            <span>Device</span>
            <strong>{results.model_info.device.toUpperCase()}</strong>
            <p>Inference runtime</p>
          </div>
        </div>
      </section>

      <section className="card detection-card">
        <div className="section-heading section-heading--compact">
          <span className="section-eyebrow">Detections</span>
          <h3>Candidate list</h3>
          <p>Hover or focus a candidate to highlight it in the overlay.</p>
        </div>

        {detections.length === 0 ? (
          <p className="empty-copy">
            No kidney stone detections were returned for this image at the current threshold.
          </p>
        ) : (
          <div className="detection-list">
            {detections.map((detection, index) => {
              const tone = getConfidenceTone(detection.confidence);
              const isActive = hoveredDetection === index;

              return (
                <button
                  type="button"
                  key={detection.id ?? index}
                  className={`detection-item detection-item--${tone} ${isActive ? 'is-active' : ''}`}
                  onMouseEnter={() => setHoveredDetection(index)}
                  onMouseLeave={() => setHoveredDetection(null)}
                  onFocus={() => setHoveredDetection(index)}
                  onBlur={() => setHoveredDetection(null)}
                  onClick={() => setHoveredDetection(isActive ? null : index)}
                >
                  <div className="detection-item-top">
                    <div className="detection-label">
                      <strong>Stone {String(index + 1).padStart(2, '0')}</strong>
                      <span>Bounding box candidate</span>
                    </div>

                    <span className={`confidence-pill confidence-pill--${tone}`}>
                      {formatPercent(detection.confidence)}
                    </span>
                  </div>

                  <div className="detection-details">
                    <div className="detail-block">
                      <span>Coordinates</span>
                      <strong>{formatCoordinates(detection.bbox)}</strong>
                    </div>

                    <div className="detail-block">
                      <span>Size</span>
                      <strong>{formatDimensions(detection.bbox)}</strong>
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>

      <section className="card metadata-card">
        <div className="section-heading section-heading--compact">
          <span className="section-eyebrow">Metadata</span>
          <h3>Run details</h3>
        </div>

        <dl className="metadata-grid">
          <div className="metadata-row">
            <dt>Timestamp</dt>
            <dd>{formatTimestamp(results.timestamp)}</dd>
          </div>

          <div className="metadata-row">
            <dt>Resolution</dt>
            <dd>{results.image_info.width} × {results.image_info.height}</dd>
          </div>

          <div className="metadata-row">
            <dt>Image format</dt>
            <dd>{results.image_info.format}</dd>
          </div>

          <div className="metadata-row">
            <dt>Detections</dt>
            <dd>{results.results.num_detections}</dd>
          </div>
        </dl>
      </section>
    </div>
  );
};

function getConfidenceTone(confidence) {
  if (confidence >= 0.8) {
    return 'high';
  }

  if (confidence >= 0.6) {
    return 'medium';
  }

  return 'low';
}

function getToneColors(tone) {
  if (tone === 'high') {
    return {
      stroke: '#fb7185',
      fill: 'rgba(251, 113, 133, 0.16)',
    };
  }

  if (tone === 'medium') {
    return {
      stroke: '#38bdf8',
      fill: 'rgba(56, 189, 248, 0.16)',
    };
  }

  return {
    stroke: '#34d399',
    fill: 'rgba(52, 211, 153, 0.16)',
  };
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatCoordinates(bbox) {
  return `(${Math.round(bbox.x1)}, ${Math.round(bbox.y1)}) → (${Math.round(bbox.x2)}, ${Math.round(bbox.y2)})`;
}

function formatDimensions(bbox) {
  return `${Math.round(bbox.x2 - bbox.x1)} × ${Math.round(bbox.y2 - bbox.y1)} px`;
}

function formatTimestamp(value) {
  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString();
}

export default ResultsDisplay;
