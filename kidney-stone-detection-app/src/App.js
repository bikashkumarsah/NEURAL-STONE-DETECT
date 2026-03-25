import React, { useCallback, useState } from 'react';
import './App.css';
import Footer from './components/Footer';
import Header from './components/Header';
import ImageUpload from './components/ImageUpload';
import ResultsDisplay from './components/ResultsDisplay';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5004';

function App() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleImageSelect = useCallback((file) => {
    setSelectedImage(file);
    setResults(null);
    setError(null);

    const reader = new FileReader();
    reader.onload = (event) => {
      setImagePreview(event.target?.result || null);
    };
    reader.readAsDataURL(file);
  }, []);

  const handleAnalyze = useCallback(async (confidenceThreshold = 0.5) => {
    if (!selectedImage) {
      setError('Please select an image before running analysis.');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('image', selectedImage);
      formData.append('confidence', confidenceThreshold);

      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json().catch(() => null);

      if (response.ok && data?.success) {
        setResults(data);
        return;
      }

      setError(data?.error || 'Analysis failed. Please try again with a different image.');
    } catch {
      setError(
        `Failed to connect to the API at ${API_BASE_URL}. Start the Flask server or set REACT_APP_API_URL.`,
      );
    } finally {
      setLoading(false);
    }
  }, [selectedImage]);

  const handleReset = useCallback(() => {
    setSelectedImage(null);
    setImagePreview(null);
    setResults(null);
    setError(null);
  }, []);

  return (
    <div className="app-shell">
      <Header />

      <main className="main-content">
        <div className="container">
          <section className="project-summary card">
            <div>
              <span className="section-eyebrow">Workflow</span>
              <h2>Upload a scan, review detections, and inspect model metadata.</h2>
            </div>

            <div className="summary-tags">
              <span className="summary-tag">Faster R-CNN inference</span>
              <span className="summary-tag">Configurable confidence threshold</span>
              <span className="summary-tag">Overlay and detection list</span>
            </div>
          </section>

          <div className="app-grid">
            <ImageUpload
              hasImage={Boolean(selectedImage)}
              imagePreview={imagePreview}
              loading={loading}
              onAnalyze={handleAnalyze}
              onImageSelect={handleImageSelect}
              onReset={handleReset}
              selectedFile={selectedImage}
            />

            <ResultsDisplay
              error={error}
              imagePreview={imagePreview}
              loading={loading}
              results={results}
            />
          </div>
        </div>
      </main>

      <Footer apiBaseUrl={API_BASE_URL} />
    </div>
  );
}

export default App;
