import React, { useEffect, useState } from 'react';
import './Header.css';

const Header = () => {
    const [isVisible, setIsVisible] = useState(false);

    useEffect(() => {
        setIsVisible(true);
    }, []);

    return (
        <header className={`futuristic-header ${isVisible ? 'visible' : ''}`}>
            <div className="header-background">
                <div className="neural-network"></div>
                <div className="floating-particles"></div>
            </div>

            <div className="container">
                <div className="header-content">
                    <div className="logo-container">
                        <div className="logo-hologram">
                            <div className="hologram-ring ring-1"></div>
                            <div className="hologram-ring ring-2"></div>
                            <div className="hologram-ring ring-3"></div>
                            <div className="logo-core">
                                <svg width="60" height="60" viewBox="0 0 60 60" className="logo-icon">
                                    <defs>
                                        <linearGradient id="neonGradient" x1="0%" y1="0%" x2="100%" y2="100%">
                                            <stop offset="0%" stopColor="#00d4ff" />
                                            <stop offset="50%" stopColor="#a855f7" />
                                            <stop offset="100%" stopColor="#00ff88" />
                                        </linearGradient>
                                    </defs>
                                    <circle cx="30" cy="30" r="25" fill="none" stroke="url(#neonGradient)" strokeWidth="2" opacity="0.6" />
                                    <circle cx="30" cy="30" r="18" fill="none" stroke="url(#neonGradient)" strokeWidth="1.5" opacity="0.8" />
                                    <circle cx="30" cy="30" r="12" fill="url(#neonGradient)" opacity="0.3" />
                                    <circle cx="25" cy="25" r="3" fill="#00ff88" opacity="0.9" />
                                    <circle cx="35" cy="20" r="2" fill="#00d4ff" opacity="0.7" />
                                    <circle cx="30" cy="35" r="2.5" fill="#a855f7" opacity="0.8" />
                                </svg>
                            </div>
                        </div>

                        <div className="logo-text">
                            <h1 className="main-title">
                                <span className="title-part" data-text="NEURAL">NEURAL</span>
                                <span className="title-part holographic-text" data-text="STONE">STONE</span>
                                <span className="title-part" data-text="DETECT">DETECT</span>
                            </h1>
                            <div className="title-underline"></div>
                        </div>
                    </div>

                    <div className="tagline-container">
                        <p className="tagline">
                            <span className="tagline-accent">AI-POWERED</span> MEDICAL IMAGING ANALYSIS
                        </p>
                        <p className="subtitle">
                            Advanced Neural Network • Real-time Detection • Clinical Precision
                        </p>
                    </div>

                    <div className="header-stats">
                        <div className="stat-item">
                            <div className="stat-value">73.6%</div>
                            <div className="stat-label">F1 SCORE</div>
                        </div>
                        <div className="stat-divider"></div>
                        <div className="stat-item">
                            <div className="stat-value">72.9%</div>
                            <div className="stat-label">PRECISION</div>
                        </div>
                        <div className="stat-divider"></div>
                        <div className="stat-item">
                            <div className="stat-value">74.4%</div>
                            <div className="stat-label">RECALL</div>
                        </div>
                        <div className="stat-divider"></div>
                        <div className="stat-item">
                            <div className="stat-value">50</div>
                            <div className="stat-label">EPOCHS</div>
                        </div>
                    </div>
                </div>
            </div>

            <div className="header-glow"></div>
        </header>
    );
};

export default Header;
