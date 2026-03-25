import React from 'react';
import './Footer.css';

const Footer = ({ apiBaseUrl }) => (
  <footer className="site-footer">
    <div className="container">
      <div className="footer-shell card">
        <div className="footer-copy-block">
          <p className="footer-brand">Neural Stone Detection</p>
          <p className="footer-copy">
            Built with React, Flask, and a Faster R-CNN model for kidney stone localization.
          </p>
          <p className="footer-disclaimer">
            For research and educational use only. This application is not approved for clinical
            diagnosis.
          </p>
        </div>

        <div className="footer-meta">
          <div className="footer-meta-item">
            <span>Default API</span>
            <strong>{apiBaseUrl}</strong>
          </div>

          <div className="footer-meta-item">
            <span>Model</span>
            <strong>Faster R-CNN</strong>
          </div>

          <div className="footer-meta-item">
            <span>License</span>
            <strong>MIT</strong>
          </div>
        </div>
      </div>
    </div>
  </footer>
);

export default Footer;
