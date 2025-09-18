import React, { useState, useRef, useEffect } from 'react';
import './ResultsDisplay.css';

const ResultsDisplay = ({ results, error, loading, imagePreview }) => {
    const [showOverlay, setShowOverlay] = useState(true);
    const [animationState, setAnimationState] = useState('idle');
    const [hoveredDetection, setHoveredDetection] = useState(null);
    const canvasRef = useRef(null);
    const imageRef = useRef(null);

    useEffect(() => {
        if (results && imagePreview && canvasRef.current && imageRef.current) {
            setAnimationState('analyzing');
            setTimeout(() => {
                drawDetections();
                setAnimationState('complete');
            }, 1000);
        }
    }, [results, imagePreview, showOverlay, hoveredDetection]);

    const drawDetections = () => {
        const canvas = canvasRef.current;
        const image = imageRef.current;
        const ctx = canvas.getContext('2d');

        if (!canvas || !image || !ctx) return;

        // Set canvas size to match image
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;

        // Clear canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        if (!showOverlay || !results?.results?.detections) return;

        // Draw futuristic grid background
        drawNeuralGrid(ctx, canvas.width, canvas.height);

        // Draw enhanced bounding boxes
        results.results.detections.forEach((detection, index) => {
            const { bbox, confidence } = detection;
            const isHovered = hoveredDetection === index;

            // Enhanced styling based on confidence and hover state
            const baseAlpha = Math.min(0.9, confidence);
            const alpha = isHovered ? Math.min(1, baseAlpha + 0.3) : baseAlpha;

            // Determine colors based on confidence levels
            let primaryColor, secondaryColor, glowColor;
            if (confidence > 0.8) {
                primaryColor = `rgba(255, 0, 127, ${alpha})`;  // High confidence - pink
                secondaryColor = `rgba(255, 0, 127, 0.2)`;
                glowColor = 'rgba(255, 0, 127, 0.6)';
            } else if (confidence > 0.6) {
                primaryColor = `rgba(0, 212, 255, ${alpha})`;  // Medium confidence - blue
                secondaryColor = `rgba(0, 212, 255, 0.2)`;
                glowColor = 'rgba(0, 212, 255, 0.6)';
            } else {
                primaryColor = `rgba(0, 255, 136, ${alpha})`;  // Low confidence - green
                secondaryColor = `rgba(0, 255, 136, 0.2)`;
                glowColor = 'rgba(0, 255, 136, 0.6)';
            }

            const x = bbox.x1;
            const y = bbox.y1;
            const width = bbox.x2 - bbox.x1;
            const height = bbox.y2 - bbox.y1;

            // Draw enhanced bounding box with neural network style
            drawNeuralBoundingBox(ctx, x, y, width, height, primaryColor, secondaryColor, glowColor, isHovered, index);

            // Draw sophisticated label
            drawNeuralLabel(ctx, x, y, confidence, index, primaryColor, isHovered);
        });
    };

    const drawNeuralGrid = (ctx, width, height) => {
        const gridSize = 30;
        ctx.strokeStyle = 'rgba(0, 212, 255, 0.1)';
        ctx.lineWidth = 1;

        for (let x = 0; x <= width; x += gridSize) {
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, height);
            ctx.stroke();
        }

        for (let y = 0; y <= height; y += gridSize) {
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(width, y);
            ctx.stroke();
        }
    };

    const drawNeuralBoundingBox = (ctx, x, y, width, height, primaryColor, secondaryColor, glowColor, isHovered, index) => {
        // Add glow effect
        if (isHovered) {
            ctx.shadowColor = glowColor;
            ctx.shadowBlur = 15;
        }

        // Draw outer glow
        ctx.strokeStyle = primaryColor;
        ctx.lineWidth = isHovered ? 4 : 3;
        ctx.setLineDash([]);
        ctx.strokeRect(x, y, width, height);

        // Draw inner fill
        ctx.fillStyle = secondaryColor;
        ctx.fillRect(x, y, width, height);

        // Draw corner markers
        const cornerSize = 20;
        ctx.strokeStyle = primaryColor;
        ctx.lineWidth = 3;

        // Top-left corner
        ctx.beginPath();
        ctx.moveTo(x, y + cornerSize);
        ctx.lineTo(x, y);
        ctx.lineTo(x + cornerSize, y);
        ctx.stroke();

        // Top-right corner
        ctx.beginPath();
        ctx.moveTo(x + width - cornerSize, y);
        ctx.lineTo(x + width, y);
        ctx.lineTo(x + width, y + cornerSize);
        ctx.stroke();

        // Bottom-left corner
        ctx.beginPath();
        ctx.moveTo(x, y + height - cornerSize);
        ctx.lineTo(x, y + height);
        ctx.lineTo(x + cornerSize, y + height);
        ctx.stroke();

        // Bottom-right corner
        ctx.beginPath();
        ctx.moveTo(x + width - cornerSize, y + height);
        ctx.lineTo(x + width, y + height);
        ctx.lineTo(x + width, y + height - cornerSize);
        ctx.stroke();

        // Draw center crosshair
        const centerX = x + width / 2;
        const centerY = y + height / 2;
        const crossSize = 10;

        ctx.beginPath();
        ctx.moveTo(centerX - crossSize, centerY);
        ctx.lineTo(centerX + crossSize, centerY);
        ctx.moveTo(centerX, centerY - crossSize);
        ctx.lineTo(centerX, centerY + crossSize);
        ctx.stroke();

        // Reset shadow
        ctx.shadowBlur = 0;
    };

    const drawNeuralLabel = (ctx, x, y, confidence, index, primaryColor, isHovered) => {
        const label = `STONE-${String(index + 1).padStart(2, '0')}`;
        const confidenceText = `${(confidence * 100).toFixed(1)}%`;

        ctx.font = 'bold 12px "JetBrains Mono", monospace';
        ctx.textAlign = 'left';

        const labelWidth = Math.max(
            ctx.measureText(label).width,
            ctx.measureText(confidenceText).width
        ) + 16;
        const labelHeight = 40;

        // Draw label background with futuristic style
        const labelY = y > labelHeight ? y - labelHeight : y + (y > 50 ? -50 : 20);

        ctx.fillStyle = isHovered ? 'rgba(0, 0, 0, 0.9)' : 'rgba(0, 0, 0, 0.8)';
        ctx.fillRect(x, labelY, labelWidth, labelHeight);

        ctx.strokeStyle = primaryColor;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, labelY, labelWidth, labelHeight);

        // Draw text
        ctx.fillStyle = primaryColor;
        ctx.textAlign = 'center';
        ctx.fillText(label, x + labelWidth / 2, labelY + 16);
        ctx.fillText(confidenceText, x + labelWidth / 2, labelY + 32);
    };

    if (loading) {
        return (
            <div className="neural-results-container fade-in-right">
                <div className="quantum-analysis-card futuristic-card">
                    <div className="neural-processing-header">
                        <h3>NEURAL ANALYSIS IN PROGRESS</h3>
                        <div className="processing-indicator active"></div>
                    </div>

                    <div className="quantum-loader">
                        <div className="loader-core">
                            <div className="orbital-rings">
                                <div className="ring ring-1"></div>
                                <div className="ring ring-2"></div>
                                <div className="ring ring-3"></div>
                            </div>
                            <div className="neural-core">
                                <svg width="60" height="60" viewBox="0 0 60 60" className="core-icon">
                                    <circle cx="30" cy="30" r="25" fill="none" stroke="var(--neon-blue)" strokeWidth="2" opacity="0.6" />
                                    <circle cx="30" cy="30" r="15" fill="none" stroke="var(--neon-purple)" strokeWidth="2" opacity="0.8" />
                                    <circle cx="30" cy="30" r="5" fill="var(--neon-cyan)" opacity="0.9" />
                                </svg>
                            </div>
                        </div>

                        <div className="processing-matrix">
                            <div className="matrix-line">INITIALIZING NEURAL PATHWAYS...</div>
                            <div className="matrix-line">LOADING R-CNN ARCHITECTURE...</div>
                            <div className="matrix-line">PROCESSING IMAGE DATA...</div>
                            <div className="matrix-line">ANALYZING MEDICAL STRUCTURES...</div>
                        </div>
                    </div>

                    <div className="analysis-stats">
                        <div className="stat-item">
                            <div className="stat-label">LAYERS ACTIVE</div>
                            <div className="stat-value">152</div>
                        </div>
                        <div className="stat-item">
                            <div className="stat-label">PARAMETERS</div>
                            <div className="stat-value">25.6M</div>
                        </div>
                        <div className="stat-item">
                            <div className="stat-label">F1 SCORE</div>
                            <div className="stat-value">73.6%</div>
                        </div>
                    </div>
                </div>
            </div>
        );
    }

    if (error) {
        return (
            <div className="neural-results-container fade-in-right">
                <div className="quantum-error-card futuristic-card">
                    <div className="error-header">
                        <div className="error-symbol">
                            <svg width="40" height="40" viewBox="0 0 40 40" fill="none">
                                <circle cx="20" cy="20" r="18" stroke="var(--neon-pink)" strokeWidth="3" fill="rgba(255, 0, 127, 0.1)" />
                                <path d="M14 14l12 12M14 26l12-12" stroke="var(--neon-pink)" strokeWidth="3" strokeLinecap="round" />
                            </svg>
                        </div>
                        <h3>NEURAL SYSTEM ERROR</h3>
                        <div className="error-code">ERR_ANALYSIS_FAILED</div>
                    </div>

                    <div className="error-details">
                        <div className="error-message">
                            <div className="message-header">SYSTEM DIAGNOSTICS:</div>
                            <div className="message-content">{error}</div>
                        </div>

                        <div className="diagnostic-solutions">
                            <div className="solution-header">RESOLUTION PROTOCOLS:</div>
                            <div className="solution-list">
                                <div className="solution-item">
                                    <span className="solution-code">01</span>
                                    <span className="solution-text">Verify backend neural network connectivity</span>
                                </div>
                                <div className="solution-item">
                                    <span className="solution-code">02</span>
                                    <span className="solution-text">Validate medical image format compatibility</span>
                                </div>
                                <div className="solution-item">
                                    <span className="solution-code">03</span>
                                    <span className="solution-text">Reinitialize quantum processing matrix</span>
                                </div>
                                <div className="solution-item">
                                    <span className="solution-code">04</span>
                                    <span className="solution-text">Execute system recalibration protocol</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        );
    }

    if (!results && !imagePreview) {
        return (
            <div className="neural-results-container fade-in-right">
                <div className="quantum-standby-card futuristic-card">
                    <div className="standby-hologram">
                        <div className="hologram-projection">
                            <svg width="80" height="80" viewBox="0 0 80 80" className="standby-icon">
                                <defs>
                                    <linearGradient id="standbyGradient" x1="0%" y1="0%" x2="100%" y2="100%">
                                        <stop offset="0%" stopColor="var(--neon-blue)" />
                                        <stop offset="50%" stopColor="var(--neon-purple)" />
                                        <stop offset="100%" stopColor="var(--neon-cyan)" />
                                    </linearGradient>
                                </defs>
                                <circle cx="40" cy="40" r="35" fill="none" stroke="url(#standbyGradient)" strokeWidth="2" opacity="0.6" />
                                <path d="M25 20l30 20-30 20V20z" fill="url(#standbyGradient)" opacity="0.8" />
                            </svg>
                        </div>
                    </div>

                    <div className="standby-content">
                        <h3>NEURAL ANALYSIS SYSTEM</h3>
                        <p className="standby-status">AWAITING INPUT DATA</p>
                        <div className="system-info">
                            <div className="info-line">• R-CNN Architecture: Ready</div>
                            <div className="info-line">• Neural Pathways: Initialized</div>
                            <div className="info-line">• Quantum Processors: Online</div>
                            <div className="info-line">• Medical Database: Connected</div>
                        </div>
                    </div>
                </div>
            </div>
        );
    }

    if (imagePreview && !results) {
        return (
            <div className="neural-results-container fade-in-right">
                <div className="quantum-ready-card futuristic-card">
                    <div className="ready-indicator">
                        <div className="pulse-core">
                            <div className="pulse-ring pulse-ring-1"></div>
                            <div className="pulse-ring pulse-ring-2"></div>
                            <div className="ready-icon">
                                <svg width="50" height="50" viewBox="0 0 50 50" fill="none">
                                    <circle cx="25" cy="25" r="20" stroke="var(--neon-green)" strokeWidth="3" fill="rgba(0, 255, 136, 0.1)" />
                                    <path d="M15 25l8 8 16-16" stroke="var(--neon-green)" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
                                </svg>
                            </div>
                        </div>
                    </div>

                    <div className="ready-content">
                        <h3>SYSTEM PRIMED FOR ANALYSIS</h3>
                        <p className="ready-status">Image data successfully acquired and preprocessed</p>
                        <div className="ready-actions">
                            <div className="action-prompt">Execute neural scan protocol to begin analysis</div>
                        </div>
                    </div>
                </div>
            </div>
        );
    }

    return (
        <div className="neural-results-container fade-in-right">
            <div className="quantum-results-card futuristic-card">
                <div className="results-control-panel">
                    <h3 className="results-title holographic-text">NEURAL ANALYSIS COMPLETE</h3>
                    <div className="control-matrix">
                        <div className="quantum-toggle">
                            <input
                                type="checkbox"
                                id="overlay-toggle"
                                checked={showOverlay}
                                onChange={(e) => setShowOverlay(e.target.checked)}
                                className="toggle-input"
                            />
                            <label htmlFor="overlay-toggle" className="toggle-label">
                                <span className="toggle-text">DETECTION OVERLAY</span>
                                <div className="toggle-switch">
                                    <div className="switch-indicator"></div>
                                </div>
                            </label>
                        </div>
                    </div>
                </div>

                <div className={`neural-image-matrix ${animationState}`}>
                    <div className="matrix-frame">
                        <div className="frame-scanlines"></div>
                        <img
                            ref={imageRef}
                            src={imagePreview}
                            alt="Neural analysis target"
                            className="analysis-image"
                            onLoad={drawDetections}
                        />
                        <canvas
                            ref={canvasRef}
                            className={`neural-overlay ${showOverlay ? 'active' : 'inactive'}`}
                        />
                    </div>
                </div>

                <div className="quantum-analysis-summary">
                    <div className="summary-matrix">
                        <div className="detection-status">
                            <div className={`status-icon ${results.results.has_kidney_stones ? 'detected' : 'clear'}`}>
                                {results.results.has_kidney_stones ? (
                                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                                        <circle cx="12" cy="12" r="10" stroke="var(--neon-pink)" strokeWidth="2" fill="rgba(255, 0, 127, 0.2)" />
                                        <path d="M12 6v6l4 2" stroke="var(--neon-pink)" strokeWidth="2" strokeLinecap="round" />
                                    </svg>
                                ) : (
                                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                                        <circle cx="12" cy="12" r="10" stroke="var(--neon-green)" strokeWidth="2" fill="rgba(0, 255, 136, 0.2)" />
                                        <path d="M9 12l2 2 4-4" stroke="var(--neon-green)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                                    </svg>
                                )}
                            </div>
                            <div className="status-text">
                                <h4>{results.results.has_kidney_stones ? 'PATHOLOGY DETECTED' : 'SCAN CLEAR'}</h4>
                                <p>{results.results.num_detections} neural detection{results.results.num_detections !== 1 ? 's' : ''} identified</p>
                            </div>
                        </div>
                    </div>

                    {results.results.detections.length > 0 && (
                        <div className="detection-matrix">
                            <div className="matrix-header">
                                <h5>DETECTION ANALYSIS</h5>
                                <div className="detection-count-badge">{results.results.detections.length}</div>
                            </div>

                            <div className="detection-grid">
                                {results.results.detections.map((detection, index) => (
                                    <div
                                        key={index}
                                        className={`detection-node ${getConfidenceClass(detection.confidence)}`}
                                        onMouseEnter={() => setHoveredDetection(index)}
                                        onMouseLeave={() => setHoveredDetection(null)}
                                    >
                                        <div className="node-header">
                                            <div className="node-id">STONE-{String(index + 1).padStart(2, '0')}</div>
                                            <div className="confidence-meter">
                                                <div className="meter-fill" style={{ width: `${detection.confidence * 100}%` }}></div>
                                                <span className="confidence-value">{(detection.confidence * 100).toFixed(1)}%</span>
                                            </div>
                                        </div>

                                        <div className="node-data">
                                            <div className="data-row">
                                                <span className="data-label">COORDINATES</span>
                                                <span className="data-value">
                                                    ({Math.round(detection.bbox.x1)},{Math.round(detection.bbox.y1)}) →
                                                    ({Math.round(detection.bbox.x2)},{Math.round(detection.bbox.y2)})
                                                </span>
                                            </div>
                                            <div className="data-row">
                                                <span className="data-label">DIMENSIONS</span>
                                                <span className="data-value">
                                                    {Math.round(detection.bbox.x2 - detection.bbox.x1)} × {Math.round(detection.bbox.y2 - detection.bbox.y1)}px
                                                </span>
                                            </div>
                                        </div>
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}

                    <div className="system-metadata">
                        <div className="metadata-header">
                            <h5>SYSTEM TELEMETRY</h5>
                            <div className="telemetry-indicator active"></div>
                        </div>

                        <div className="telemetry-grid">
                            <div className="telemetry-item">
                                <div className="telemetry-label">ANALYSIS TIMESTAMP</div>
                                <div className="telemetry-value">{new Date(results.timestamp).toLocaleString()}</div>
                            </div>
                            <div className="telemetry-item">
                                <div className="telemetry-label">IMAGE RESOLUTION</div>
                                <div className="telemetry-value">{results.image_info.width} × {results.image_info.height}</div>
                            </div>
                            <div className="telemetry-item">
                                <div className="telemetry-label">CONFIDENCE MATRIX</div>
                                <div className="telemetry-value">{(results.model_info.confidence_threshold * 100).toFixed(0)}% THRESHOLD</div>
                            </div>
                            <div className="telemetry-item">
                                <div className="telemetry-label">PROCESSING UNIT</div>
                                <div className="telemetry-value">{results.model_info.device.toUpperCase()}</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );

    function getConfidenceClass(confidence) {
        if (confidence > 0.8) return 'high-confidence';
        if (confidence > 0.6) return 'medium-confidence';
        return 'low-confidence';
    }
};

export default ResultsDisplay;
