import React from 'react';
import './Header.css';

const metrics = [
  { label: 'Precision', value: '72.9%' },
  { label: 'Recall', value: '74.4%' },
  { label: 'F1 score', value: '73.6%' },
  { label: 'Epochs', value: '50' },
];

const Header = () => (
  <header className="site-header">
    <div className="container header-layout">
      <div className="hero-copy">
        <span className="section-eyebrow">Kidney stone detection</span>
        <h1>Cleaner interface for Faster R-CNN kidney stone analysis.</h1>
        <p>
          Upload a scan image, send it to the Flask inference API, and review detections in a
          simpler medical-style dashboard.
        </p>

        <div className="hero-badges">
          <span className="hero-badge">React frontend</span>
          <span className="hero-badge">Flask API</span>
          <span className="hero-badge">ResNet-50 Faster R-CNN</span>
        </div>
      </div>

      <aside className="header-panel card">
        <div className="header-panel-top">
          <span className="status-pill status-pill--success">Model snapshot</span>
          <span className="header-panel-label">Research use only</span>
        </div>

        <div className="header-metrics">
          {metrics.map((metric) => (
            <div className="header-metric" key={metric.label}>
              <span>{metric.label}</span>
              <strong>{metric.value}</strong>
            </div>
          ))}
        </div>

        <p className="header-note">
          The API returns bounding boxes, confidence scores, image metadata, and device
          information for each inference run.
        </p>
      </aside>
    </div>
  </header>
);

export default Header;
