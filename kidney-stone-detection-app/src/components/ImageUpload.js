import React, { useRef, useState } from 'react';
import './ImageUpload.css';

const MAX_FILE_SIZE_MB = 10;

const ImageUpload = ({
  hasImage,
  imagePreview,
  loading,
  onAnalyze,
  onImageSelect,
  onReset,
  selectedFile,
}) => {
  const fileInputRef = useRef(null);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.5);
  const [dragActive, setDragActive] = useState(false);
  const [fileError, setFileError] = useState('');

  const openFilePicker = () => {
    fileInputRef.current?.click();
  };

  const validateAndSelectFile = (file) => {
    if (!file) {
      return;
    }

    if (!file.type.startsWith('image/')) {
      setFileError('Please choose a valid image file.');
      return;
    }

    if (file.size > MAX_FILE_SIZE_MB * 1024 * 1024) {
      setFileError(`Please upload an image smaller than ${MAX_FILE_SIZE_MB} MB.`);
      return;
    }

    setFileError('');
    onImageSelect(file);
  };

  const handleFileInput = (event) => {
    validateAndSelectFile(event.target.files?.[0]);
    event.target.value = '';
  };

  const handleDrag = (event) => {
    event.preventDefault();
    event.stopPropagation();

    if (event.type === 'dragenter' || event.type === 'dragover') {
      setDragActive(true);
      return;
    }

    setDragActive(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setDragActive(false);
    validateAndSelectFile(event.dataTransfer.files?.[0]);
  };

  const handleDropzoneKeyDown = (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      openFilePicker();
    }
  };

  return (
    <div className="upload-column">
      <section className="card upload-card">
        <div className="section-heading">
          <span className="section-eyebrow">Step 1</span>
          <h2>Upload a scan image</h2>
          <p>Select an image and then run inference against the Flask API.</p>
        </div>

        {!imagePreview ? (
          <div
            className={`upload-dropzone ${dragActive ? 'is-active' : ''}`}
            onClick={openFilePicker}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            onKeyDown={handleDropzoneKeyDown}
            role="button"
            tabIndex={0}
          >
            <div className="upload-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none">
                <path d="M12 16V5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
                <path
                  d="M8 9l4-4 4 4"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <path
                  d="M4 18.5h16"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <h3>Drag and drop an image</h3>
            <p>Or click here to browse from your computer.</p>
            <button type="button" className="button button--primary">
              Choose image
            </button>
            <span className="helper-text">
              Standard image formats work best. Large medical formats may need preprocessing first.
            </span>
          </div>
        ) : (
          <div className="preview-block">
            <div className="preview-media">
              <img src={imagePreview} alt="Selected scan preview" className="preview-image" />
            </div>

            <div className="preview-meta">
              <div>
                <h3>{selectedFile?.name || 'Selected image'}</h3>
                <p>
                  {selectedFile
                    ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB`
                    : 'Ready for analysis'}
                </p>
              </div>

              <button
                type="button"
                className="button button--secondary"
                onClick={onReset}
                disabled={loading}
              >
                Remove image
              </button>
            </div>
          </div>
        )}

        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          className="file-input"
          onChange={handleFileInput}
          disabled={loading}
        />

        {fileError && <p className="form-message form-message--error">{fileError}</p>}

        {hasImage && (
          <div className="analysis-controls">
            <div className="section-heading section-heading--compact">
              <span className="section-eyebrow">Step 2</span>
              <h3>Run analysis</h3>
              <p>Set the confidence threshold before sending the image to the model.</p>
            </div>

            <div className="slider-row">
              <label htmlFor="confidence-threshold">Confidence threshold</label>
              <span>{Math.round(confidenceThreshold * 100)}%</span>
            </div>

            <input
              id="confidence-threshold"
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={confidenceThreshold}
              onChange={(event) => setConfidenceThreshold(parseFloat(event.target.value))}
              className="confidence-slider"
              disabled={loading}
            />

            <div className="range-hints">
              <span>More detections</span>
              <span>Stricter detections</span>
            </div>

            <div className="action-row">
              <button
                type="button"
                className="button button--primary"
                onClick={() => onAnalyze(confidenceThreshold)}
                disabled={loading}
              >
                {loading ? 'Analyzing...' : 'Run analysis'}
              </button>

              <button
                type="button"
                className="button button--ghost"
                onClick={onReset}
                disabled={loading}
              >
                Reset
              </button>
            </div>
          </div>
        )}
      </section>

      <section className="card guide-card">
        <div className="section-heading section-heading--compact">
          <span className="section-eyebrow">Workflow</span>
          <h3>What this page does</h3>
        </div>

        <ul className="guide-list">
          <li>Uploads the selected image to the Flask prediction endpoint.</li>
          <li>Applies the chosen confidence threshold to the inference request.</li>
          <li>Shows detections, bounding boxes, and image metadata in a simpler layout.</li>
        </ul>

        <p className="guide-note">
          This interface is designed for demos, learning, and research workflows. It is not a
          clinical diagnosis tool.
        </p>
      </section>
    </div>
  );
};

export default ImageUpload;
