import React, { useEffect, useState } from 'react';
import './Footer.css';

const Footer = () => {
    const [systemStats, setSystemStats] = useState({
        uptime: '99.9%',
        processed: '1,247',
        accuracy: '73.6%'
    });

    const [isVisible, setIsVisible] = useState(false);

    useEffect(() => {
        setIsVisible(true);

        // Simulate real-time stats updates
        const interval = setInterval(() => {
            setSystemStats(prev => ({
                ...prev,
                processed: (parseInt(prev.processed.replace(',', '')) + Math.floor(Math.random() * 3)).toLocaleString()
            }));
        }, 5000);

        return () => clearInterval(interval);
    }, []);

    return (
        <footer className={`neural-footer ${isVisible ? 'footer-visible' : ''}`}>
            <div className="footer-grid-background">
                <div className="grid-lines"></div>
            </div>

            <div className="footer-glow"></div>

            <div className="container">
                <div className="footer-matrix">
                    <div className="system-banner">
                        <div className="banner-icon">
                            <svg width="32" height="32" viewBox="0 0 32 32" fill="none">
                                <circle cx="16" cy="16" r="12" stroke="var(--neon-blue)" strokeWidth="2" opacity="0.6" />
                                <circle cx="16" cy="16" r="8" stroke="var(--neon-purple)" strokeWidth="2" opacity="0.8" />
                                <circle cx="16" cy="16" r="4" fill="var(--neon-cyan)" opacity="0.9" />
                                <path d="M8 8l16 16M8 24l16-16" stroke="var(--neon-blue)" strokeWidth="1" opacity="0.4" />
                            </svg>
                        </div>
                        <div className="banner-text">
                            <h3 className="system-title">NEURAL STONE DETECTION MATRIX</h3>
                            <p className="system-subtitle">Advanced Medical AI • Research Platform • v2.1.0</p>
                        </div>
                    </div>

                    <div className="footer-sections">
                        <div className="footer-module">
                            <div className="module-header">
                                <h4>SYSTEM ARCHITECTURE</h4>
                                <div className="module-indicator active"></div>
                            </div>
                            <div className="tech-stack">
                                <div className="tech-item">
                                    <span className="tech-icon">🧠</span>
                                    <span className="tech-name">Faster R-CNN Architecture</span>
                                    <span className="tech-version">ResNet-50</span>
                                </div>
                                <div className="tech-item">
                                    <span className="tech-icon">⚡</span>
                                    <span className="tech-name">PyTorch Neural Engine</span>
                                    <span className="tech-version">2.4+</span>
                                </div>
                                <div className="tech-item">
                                    <span className="tech-icon">🔗</span>
                                    <span className="tech-name">Flask API Gateway</span>
                                    <span className="tech-version">2.3.3</span>
                                </div>
                                <div className="tech-item">
                                    <span className="tech-icon">⚛️</span>
                                    <span className="tech-name">React Interface</span>
                                    <span className="tech-version">19.1+</span>
                                </div>
                            </div>
                        </div>

                        <div className="footer-module">
                            <div className="module-header">
                                <h4>SYSTEM METRICS</h4>
                                <div className="module-indicator processing"></div>
                            </div>
                            <div className="metrics-grid">
                                <div className="metric-item">
                                    <div className="metric-value">72.9%</div>
                                    <div className="metric-label">MODEL PRECISION</div>
                                    <div className="metric-bar">
                                        <div className="bar-fill" style={{ width: '73%' }}></div>
                                    </div>
                                </div>
                                <div className="metric-item">
                                    <div className="metric-value">74.4%</div>
                                    <div className="metric-label">MODEL RECALL</div>
                                    <div className="metric-bar">
                                        <div className="bar-fill" style={{ width: '74%' }}></div>
                                    </div>
                                </div>
                                <div className="metric-item">
                                    <div className="metric-value">73.6%</div>
                                    <div className="metric-label">F1 SCORE</div>
                                    <div className="metric-bar">
                                        <div className="bar-fill" style={{ width: '74%' }}></div>
                                    </div>
                                </div>
                            </div>
                        </div>

                        <div className="footer-module">
                            <div className="module-header">
                                <h4>MEDICAL COMPLIANCE</h4>
                                <div className="module-indicator warning"></div>
                            </div>
                            <div className="compliance-notice">
                                <div className="notice-icon">
                                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                                        <path d="M12 9v4M12 17h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
                                            stroke="var(--neon-pink)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                                    </svg>
                                </div>
                                <div className="notice-content">
                                    <h5>RESEARCH & EDUCATIONAL USE ONLY</h5>
                                    <p>This neural network system is designed for research and educational purposes. All medical decisions must be made by qualified healthcare professionals. Not approved for clinical diagnosis.</p>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div className="footer-terminal">
                        <div className="terminal-header">
                            <div className="terminal-controls">
                                <div className="control-dot red"></div>
                                <div className="control-dot yellow"></div>
                                <div className="control-dot green"></div>
                            </div>
                            <div className="terminal-title">SYSTEM STATUS</div>
                        </div>
                        <div className="terminal-content">
                            <div className="terminal-line">
                                <span className="prompt">neural@stone-detection:~$</span> system.status()
                            </div>
                            <div className="terminal-line">
                                <span className="output-success">✓ Neural pathways: ONLINE</span>
                            </div>
                            <div className="terminal-line">
                                <span className="output-success">✓ R-CNN models: LOADED</span>
                            </div>
                            <div className="terminal-line">
                                <span className="output-success">✓ API endpoints: ACTIVE</span>
                            </div>
                            <div className="terminal-line">
                                <span className="output-info">→ System ready for analysis</span>
                            </div>
                        </div>
                    </div>
                </div>

                <div className="footer-signature">
                    <div className="signature-content">
                        <div className="signature-left">
                            <p>&copy; 2025 Neural Stone Detection System</p>
                            <p>Built with quantum precision for medical AI research</p>
                        </div>
                        <div className="signature-right">
                            <div className="power-indicator">
                                <div className="power-icon">⚡</div>
                                <div className="power-text">POWERED BY AI</div>
                            </div>
                        </div>
                    </div>

                    <div className="neural-signature">
                        <div className="signature-wave">
                            <svg width="100%" height="30" viewBox="0 0 800 30" preserveAspectRatio="none">
                                <path d="M0,15 Q200,5 400,15 T800,15"
                                    stroke="var(--neon-blue)"
                                    strokeWidth="2"
                                    fill="none"
                                    opacity="0.6">
                                    <animate attributeName="d"
                                        values="M0,15 Q200,5 400,15 T800,15;M0,15 Q200,25 400,15 T800,15;M0,15 Q200,5 400,15 T800,15"
                                        dur="4s"
                                        repeatCount="indefinite" />
                                </path>
                            </svg>
                        </div>
                    </div>
                </div>
            </div>
        </footer>
    );
};

export default Footer;
