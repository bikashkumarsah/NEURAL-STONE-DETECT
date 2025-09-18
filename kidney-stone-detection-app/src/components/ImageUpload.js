import React, { useRef, useState, useEffect } from 'react';
import './ImageUpload.css';

const ImageUpload = ({ onImageSelect, imagePreview, loading, onAnalyze, onReset, hasImage }) => {
    const fileInputRef = useRef(null);
    const [confidenceThreshold, setConfidenceThreshold] = useState(0.5);
    const [dragActive, setDragActive] = useState(false);
    const [uploadProgress, setUploadProgress] = useState(0);
    const [isAnimating, setIsAnimating] = useState(false);

    const handleFileSelect = (file) => {
        if (file && file.type.startsWith('image/')) {
            setIsAnimating(true);
            setUploadProgress(0);

            // Simulate upload progress
            const interval = setInterval(() => {
                setUploadProgress(prev => {
                    if (prev >= 100) {
                        clearInterval(interval);
                        setTimeout(() => {
                            onImageSelect(file);
                            setIsAnimating(false);
                        }, 300);
                        return 100;
                    }
                    return prev + 10;
                });
            }, 50);
        } else {
            // Show futuristic error
            showError('Invalid file format. Please select a medical image file.');
        }
    };

    const showError = (message) => {
        // Create a futuristic error notification
        const errorEl = document.createElement('div');
        errorEl.className = 'futuristic-error';
        errorEl.textContent = message;
        document.body.appendChild(errorEl);

        setTimeout(() => {
            errorEl.remove();
        }, 4000);
    };

    const handleFileInput = (e) => {
        const file = e.target.files[0];
        if (file) {
            handleFileSelect(file);
        }
    };

    const handleDrag = (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (e.type === "dragenter" || e.type === "dragover") {
            setDragActive(true);
        } else if (e.type === "dragleave") {
            setDragActive(false);
        }
    };

    const handleDrop = (e) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(false);

        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    };

    const handleButtonClick = () => {
        fileInputRef.current?.click();
    };

    const getConfidenceColor = (value) => {
        if (value < 0.3) return 'var(--neon-green)';
        if (value < 0.7) return 'var(--neon-cyan)';
        return 'var(--neon-pink)';
    };

    return (
        <div className="futuristic-upload-container fade-in-left">
            <div className="neural-upload-card futuristic-card">
                <div className="card-header">
                    <div className="header-icon">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                            <path d="M12 2L2 7L12 12L22 7L12 2Z" stroke="currentColor" strokeWidth="2" />
                            <path d="M2 17L12 22L22 17" stroke="currentColor" strokeWidth="2" />
                            <path d="M2 12L12 17L22 12" stroke="currentColor" strokeWidth="2" />
                        </svg>
                    </div>
                    <h2 className="holographic-text">NEURAL UPLOAD PROTOCOL</h2>
                    <div className="header-line"></div>
                </div>

                {!imagePreview ? (
                    <div
                        className={`quantum-upload-zone ${dragActive ? 'drag-active' : ''} ${isAnimating ? 'uploading' : ''}`}
                        onDragEnter={handleDrag}
                        onDragLeave={handleDrag}
                        onDragOver={handleDrag}
                        onDrop={handleDrop}
                    >
                        <div className="upload-hologram">
                            <div className="hologram-layers">
                                <div className="layer layer-1"></div>
                                <div className="layer layer-2"></div>
                                <div className="layer layer-3"></div>
                            </div>
                            <div className="upload-core">
                                <svg width="60" height="60" viewBox="0 0 60 60" className="upload-icon">
                                    <defs>
                                        <linearGradient id="uploadGradient" x1="0%" y1="0%" x2="100%" y2="100%">
                                            <stop offset="0%" stopColor="var(--neon-blue)" />
                                            <stop offset="100%" stopColor="var(--neon-purple)" />
                                        </linearGradient>
                                    </defs>
                                    <circle cx="30" cy="30" r="25" fill="none" stroke="url(#uploadGradient)" strokeWidth="2" opacity="0.6" />
                                    <path d="M30 15v20m-10-10l10-10 10 10" stroke="url(#uploadGradient)" strokeWidth="3" fill="none" strokeLinecap="round" strokeLinejoin="round" />
                                </svg>
                            </div>
                        </div>

                        {isAnimating && (
                            <div className="upload-progress">
                                <div className="progress-ring">
                                    <svg width="100" height="100">
                                        <circle cx="50" cy="50" r="45" stroke="rgba(0, 212, 255, 0.2)" strokeWidth="2" fill="none" />
                                        <circle
                                            cx="50"
                                            cy="50"
                                            r="45"
                                            stroke="var(--neon-blue)"
                                            strokeWidth="2"
                                            fill="none"
                                            strokeDasharray={`${uploadProgress * 2.827} 282.7`}
                                            strokeLinecap="round"
                                            style={{
                                                transform: 'rotate(-90deg)',
                                                transformOrigin: '50px 50px',
                                                filter: 'drop-shadow(0 0 10px var(--neon-blue))'
                                            }}
                                        />
                                    </svg>
                                    <div className="progress-text">{uploadProgress}%</div>
                                </div>
                            </div>
                        )}

                        <div className="upload-content">
                            <p className="upload-prompt">
                                <span className="prompt-accent">DRAG & DROP</span> MEDICAL IMAGE
                            </p>
                            <p className="upload-divider">OR</p>
                            <button
                                type="button"
                                className="neon-button primary"
                                onClick={handleButtonClick}
                                disabled={loading || isAnimating}
                            >
                                SELECT FILE
                            </button>
                            <p className="format-info">
                                SUPPORTED: JPG • PNG • DICOM • TIFF
                            </p>
                        </div>

                        <input
                            ref={fileInputRef}
                            type="file"
                            accept="image/*,.dcm,.dicom"
                            onChange={handleFileInput}
                            className="file-input"
                            disabled={loading || isAnimating}
                        />
                    </div>
                ) : (
                    <div className="neural-preview-container">
                        <div className="preview-frame">
                            <div className="frame-corners">
                                <div className="corner top-left"></div>
                                <div className="corner top-right"></div>
                                <div className="corner bottom-left"></div>
                                <div className="corner bottom-right"></div>
                            </div>
                            <div className="scan-lines"></div>
                            <img src={imagePreview} alt="Medical scan analysis target" className="preview-image" />
                            <div className="image-overlay">
                                <div className="scan-grid"></div>
                            </div>
                        </div>

                        <div className="preview-actions">
                            <button
                                className="neon-button danger"
                                onClick={onReset}
                                disabled={loading}
                            >
                                RESET SCAN
                            </button>
                        </div>
                    </div>
                )}

                {hasImage && (
                    <div className="neural-analysis-panel">
                        <div className="panel-header">
                            <h3>ANALYSIS PARAMETERS</h3>
                            <div className="status-indicator processing">READY</div>
                        </div>

                        <div className="confidence-matrix">
                            <div className="matrix-label">
                                <span>CONFIDENCE THRESHOLD</span>
                                <span className="threshold-value" style={{ color: getConfidenceColor(confidenceThreshold) }}>
                                    {(confidenceThreshold * 100).toFixed(0)}%
                                </span>
                            </div>
                            <div className="quantum-slider-container">
                                <input
                                    type="range"
                                    min="0.1"
                                    max="0.9"
                                    step="0.05"
                                    value={confidenceThreshold}
                                    onChange={(e) => setConfidenceThreshold(parseFloat(e.target.value))}
                                    disabled={loading}
                                    className="quantum-slider"
                                    style={{
                                        background: `linear-gradient(to right, var(--neon-green) 0%, var(--neon-cyan) 50%, var(--neon-pink) 100%)`
                                    }}
                                />
                                <div className="slider-markers">
                                    <span className="marker low">LOW</span>
                                    <span className="marker medium">MED</span>
                                    <span className="marker high">HIGH</span>
                                </div>
                            </div>
                        </div>

                        <button
                            className={`neural-analyze-btn ${loading ? 'analyzing' : ''}`}
                            onClick={() => onAnalyze(confidenceThreshold)}
                            disabled={loading}
                        >
                            <div className="btn-background"></div>
                            <div className="btn-content">
                                {loading ? (
                                    <>
                                        <div className="neural-spinner">
                                            <div className="spinner-ring"></div>
                                            <div className="spinner-ring"></div>
                                            <div className="spinner-ring"></div>
                                        </div>
                                        <span>NEURAL PROCESSING...</span>
                                    </>
                                ) : (
                                    <>
                                        <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
                                            <circle cx="10" cy="10" r="8" stroke="currentColor" strokeWidth="2" />
                                            <circle cx="10" cy="10" r="3" fill="currentColor" />
                                            <path d="M10 2v2m0 12v2m8-8h-2M4 10H2m13.66-5.66l-1.42 1.42M6.76 14.24l-1.42 1.42m11.32 0l-1.42-1.42M6.76 5.76L5.34 4.34" stroke="currentColor" strokeWidth="2" />
                                        </svg>
                                        <span>INITIATE SCAN</span>
                                    </>
                                )}
                            </div>
                        </button>
                    </div>
                )}
            </div>

            <div className="neural-info-matrix futuristic-card">
                <div className="matrix-header">
                    <h3>SYSTEM PROTOCOL</h3>
                    <div className="protocol-version">v2.1.0</div>
                </div>

                <div className="protocol-steps">
                    <div className="step">
                        <div className="step-number">01</div>
                        <div className="step-content">
                            <h4>IMAGE ACQUISITION</h4>
                            <p>Upload medical imaging data (CT, MRI, Ultrasound)</p>
                        </div>
                    </div>

                    <div className="step">
                        <div className="step-number">02</div>
                        <div className="step-content">
                            <h4>NEURAL PREPROCESSING</h4>
                            <p>AI normalization and enhancement protocols</p>
                        </div>
                    </div>

                    <div className="step">
                        <div className="step-number">03</div>
                        <div className="step-content">
                            <h4>R-CNN ANALYSIS</h4>
                            <p>Deep learning object detection and classification</p>
                        </div>
                    </div>

                    <div className="step">
                        <div className="step-number">04</div>
                        <div className="step-content">
                            <h4>RESULT SYNTHESIS</h4>
                            <p>Generate diagnostic visualization and metrics</p>
                        </div>
                    </div>
                </div>

                <div className="protocol-warning">
                    <div className="warning-icon">⚠</div>
                    <div className="warning-content">
                        <h4>MEDICAL DISCLAIMER</h4>
                        <p>This neural network is designed for research and educational purposes. All diagnostic decisions should be made by qualified medical professionals.</p>
                    </div>
                </div>
            </div>
        </div>
    );
};

export default ImageUpload;
