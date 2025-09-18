import React, { useState, useCallback } from 'react';
import './App.css';
import ImageUpload from './components/ImageUpload';
import ResultsDisplay from './components/ResultsDisplay';
import Header from './components/Header';
import Footer from './components/Footer';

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

    // Create preview
    const reader = new FileReader();
    reader.onload = (e) => {
      setImagePreview(e.target.result);
    };
    reader.readAsDataURL(file);
  }, []);

  const handleAnalyze = useCallback(async (confidenceThreshold = 0.5) => {
    if (!selectedImage) {
      setError('Please select an image first');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('image', selectedImage);
      formData.append('confidence', confidenceThreshold);

      const apiBase = process.env.REACT_APP_API_URL || 'http://localhost:5000';
      const response = await fetch(`${apiBase}/predict`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (response.ok && data.success) {
        setResults(data);
      } else {
        setError(data.error || 'Analysis failed');
      }
    } catch (err) {
      setError('Failed to connect to the server. Please make sure the backend is running.');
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
    <div className="App">
      <Header />

      <main className="main-content">
        <div className="container">
          <div className="app-grid">
            <div className="upload-section">
              <ImageUpload
                onImageSelect={handleImageSelect}
                imagePreview={imagePreview}
                loading={loading}
                onAnalyze={handleAnalyze}
                onReset={handleReset}
                hasImage={!!selectedImage}
              />
            </div>

            <div className="results-section">
              <ResultsDisplay
                results={results}
                error={error}
                loading={loading}
                imagePreview={imagePreview}
              />
            </div>
          </div>
        </div>
      </main>

      <Footer />
    </div>
  );
}

export default App;
