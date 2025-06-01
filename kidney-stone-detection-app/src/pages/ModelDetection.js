import React, { useState, useRef } from 'react';
import {
    Box,
    Container,
    Typography,
    Paper,
    Grid,
    Button,
    Card,
    CardContent,
    LinearProgress,
    Alert,
    Chip,
    CardMedia,
    Dialog,
    DialogContent,
    DialogActions,
    DialogTitle,
    IconButton,
} from '@mui/material';
import { CloudUpload, Psychology, Biotech, Image as ImageIcon, Close, ZoomIn } from '@mui/icons-material';

const ModelDetection = () => {
    const [selectedFile, setSelectedFile] = useState(null);
    const [imagePreview, setImagePreview] = useState(null);
    const [loading, setLoading] = useState(false);
    const [results, setResults] = useState(null);
    const [error, setError] = useState(null);
    const [modalOpen, setModalOpen] = useState(false);
    const [modalImage, setModalImage] = useState({ src: '', title: '', type: '' });
    const canvasRef = useRef(null);

    const handleFileUpload = (event) => {
        const file = event.target.files[0];
        if (file) {
            setSelectedFile(file);
            setResults(null);
            setError(null);

            // Create image preview
            const reader = new FileReader();
            reader.onload = (e) => {
                setImagePreview(e.target.result);
            };
            reader.readAsDataURL(file);
        }
    };

    const drawBoundingBoxes = (imageElement, detections) => {
        const canvas = canvasRef.current;
        if (!canvas || !detections) return;

        const ctx = canvas.getContext('2d');
        canvas.width = imageElement.width;
        canvas.height = imageElement.height;

        // Draw the image
        ctx.drawImage(imageElement, 0, 0);

        // Draw bounding boxes
        detections.forEach((detection, index) => {
            if (detection.bbox && detection.confidence > 0.5) {
                const [x, y, width, height] = detection.bbox;

                // Draw bounding box
                ctx.strokeStyle = '#ff0000';
                ctx.lineWidth = 3;
                ctx.strokeRect(x, y, width, height);

                // Draw small detection number badge only
                const numberLabel = `${index + 1}`;
                const badgeSize = 8;
                let badgeX, badgeY;

                // Position circles on different edges to avoid overlap
                if (index === 0) {
                    // First detection: top-left corner, outside the box
                    badgeX = x - badgeSize / 2;
                    badgeY = y - badgeSize / 2;
                } else if (index === 1) {
                    // Second detection: top-right corner, outside the box
                    badgeX = x + width - badgeSize / 2;
                    badgeY = y - badgeSize / 2;
                } else if (index === 2) {
                    // Third detection: bottom-left corner, outside the box
                    badgeX = x - badgeSize / 2;
                    badgeY = y + height - badgeSize / 2;
                } else {
                    // Additional detections: bottom-right corner, outside the box
                    badgeX = x + width - badgeSize / 2;
                    badgeY = y + height - badgeSize / 2;
                }

                // Ensure badge stays within canvas bounds
                badgeX = Math.max(badgeSize / 2, Math.min(badgeX, canvas.width - badgeSize / 2));
                badgeY = Math.max(badgeSize / 2, Math.min(badgeY, canvas.height - badgeSize / 2));

                // Badge background (small yellow circle)
                ctx.fillStyle = 'rgba(255, 215, 0, 0.95)';
                ctx.beginPath();
                ctx.arc(badgeX + badgeSize / 2, badgeY + badgeSize / 2, badgeSize / 2, 0, 2 * Math.PI);
                ctx.fill();

                // Badge border
                ctx.strokeStyle = 'rgba(0, 0, 0, 0.8)';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.arc(badgeX + badgeSize / 2, badgeY + badgeSize / 2, badgeSize / 2, 0, 2 * Math.PI);
                ctx.stroke();

                // Badge text
                ctx.fillStyle = '#000000';
                ctx.font = 'bold 10px Arial';
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                ctx.fillText(numberLabel, badgeX + badgeSize / 2, badgeY + badgeSize / 2);
            }
        });
    };

    const handleAnalyze = async () => {
        if (!selectedFile) return;

        setLoading(true);
        setError(null);

        try {
            const formData = new FormData();
            formData.append('image', selectedFile);

            // Call your Flask backend API
            const response = await fetch('/api/detect', {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();

            // Transform the API response to match the expected format
            const transformedResults = {
                rcnn: {
                    detected: data.results.rcnn.detected,
                    confidence: data.results.rcnn.confidence,
                    detections: data.results.rcnn.detections,
                    processingTime: data.results.rcnn.processingTime
                },
                alexnet: {
                    detected: data.results.alexnet.detected,
                    confidence: data.results.alexnet.confidence,
                    processingTime: data.results.alexnet.processingTime
                }
            };

            setResults(transformedResults);

            // If R-CNN results include bounding boxes, draw them
            if (transformedResults.rcnn && transformedResults.rcnn.detections && imagePreview) {
                const img = new Image();
                img.onload = () => {
                    drawBoundingBoxes(img, transformedResults.rcnn.detections);
                };
                img.src = imagePreview;
            }

        } catch (err) {
            console.error('Error analyzing image:', err);
            setError(`Failed to analyze image: ${err.message}`);

            // Fallback to demo results for development
            setResults({
                rcnn: {
                    detected: true,
                    confidence: 0.87,
                    detections: [
                        {
                            bbox: [150, 100, 200, 180],
                            confidence: 0.87,
                            class: 'kidney_stone'
                        }
                    ],
                    processingTime: 1.2
                },
                alexnet: {
                    detected: true,
                    confidence: 0.92,
                    processingTime: 0.3
                }
            });

            // Draw demo bounding box for development
            if (imagePreview) {
                const img = new Image();
                img.onload = () => {
                    drawBoundingBoxes(img, [
                        {
                            bbox: [150, 100, 200, 180],
                            confidence: 0.87,
                            class: 'kidney_stone'
                        }
                    ]);
                };
                img.src = imagePreview;
            }
        } finally {
            setLoading(false);
        }
    };

    const handleImageClick = (imageSrc, title, type = 'image') => {
        setModalImage({ src: imageSrc, title, type });
        setModalOpen(true);
    };

    const handleModalClose = () => {
        setModalOpen(false);
        setModalImage({ src: '', title: '', type: '' });
    };

    return (
        <Container maxWidth="lg" sx={{ py: 4 }}>
            <div>
                <Typography variant="h3" component="h1" gutterBottom align="center">
                    AI Model Detection
                </Typography>
                <Typography variant="h6" color="text.secondary" align="center" sx={{ mb: 4 }}>
                    Upload a medical image to detect kidney stones using our trained AI models
                </Typography>

                <Grid container spacing={4}>
                    {/* Upload and Image Display Section */}
                    <Grid item xs={12} md={6}>
                        <Paper elevation={3} sx={{ p: 3, height: '100%' }}>
                            <Typography variant="h5" gutterBottom>
                                Upload Medical Image
                            </Typography>

                            <Box
                                sx={{
                                    border: '2px dashed #ccc',
                                    borderRadius: 2,
                                    p: 4,
                                    textAlign: 'center',
                                    mb: 3,
                                    cursor: 'pointer',
                                    '&:hover': {
                                        borderColor: 'primary.main',
                                        backgroundColor: 'action.hover'
                                    }
                                }}
                                component="label"
                            >
                                <input
                                    type="file"
                                    accept="image/*"
                                    onChange={handleFileUpload}
                                    style={{ display: 'none' }}
                                />
                                <CloudUpload sx={{ fontSize: 48, color: 'text.secondary', mb: 2 }} />
                                <Typography variant="body1">
                                    {selectedFile ? selectedFile.name : 'Click to upload medical image'}
                                </Typography>
                                <Typography variant="body2" color="text.secondary">
                                    Supported formats: JPG, PNG, DICOM
                                </Typography>
                            </Box>

                            {/* Image Preview */}
                            {imagePreview && (
                                <Box sx={{ mb: 3 }}>
                                    <Typography variant="h6" gutterBottom>
                                        Original Image
                                    </Typography>
                                    <Box
                                        sx={{
                                            position: 'relative',
                                            display: 'inline-block',
                                            cursor: 'pointer',
                                            '&:hover': {
                                                opacity: 0.8,
                                                '& .zoom-overlay': {
                                                    opacity: 1
                                                }
                                            }
                                        }}
                                        onClick={() => handleImageClick(imagePreview, 'Original Medical Image')}
                                    >
                                        <img
                                            src={imagePreview}
                                            alt="Uploaded medical image"
                                            style={{
                                                maxWidth: '100%',
                                                maxHeight: 300,
                                                borderRadius: 8,
                                                border: '1px solid #ddd',
                                                transition: 'opacity 0.2s'
                                            }}
                                        />
                                        <Box
                                            className="zoom-overlay"
                                            sx={{
                                                position: 'absolute',
                                                top: 8,
                                                right: 8,
                                                backgroundColor: 'rgba(0,0,0,0.6)',
                                                borderRadius: '50%',
                                                padding: 1,
                                                opacity: 0,
                                                transition: 'opacity 0.2s',
                                                display: 'flex',
                                                alignItems: 'center',
                                                justifyContent: 'center'
                                            }}
                                        >
                                            <ZoomIn sx={{ color: 'white', fontSize: 20 }} />
                                        </Box>
                                    </Box>
                                </Box>
                            )}

                            {/* Annotated Results */}
                            {results && results.rcnn && (
                                <Box sx={{ mb: 3 }}>
                                    <Typography variant="h6" gutterBottom>
                                        R-CNN Detection Results
                                    </Typography>
                                    <Box
                                        sx={{
                                            position: 'relative',
                                            display: 'inline-block',
                                            cursor: 'pointer',
                                            '&:hover': {
                                                opacity: 0.8,
                                                '& .zoom-overlay': {
                                                    opacity: 1
                                                }
                                            }
                                        }}
                                        onClick={() => {
                                            const canvas = canvasRef.current;
                                            if (canvas) {
                                                const dataURL = canvas.toDataURL('image/png');
                                                handleImageClick(dataURL, 'R-CNN Detection with Bounding Boxes');
                                            }
                                        }}
                                    >
                                        <canvas
                                            ref={canvasRef}
                                            style={{
                                                maxWidth: '100%',
                                                borderRadius: 8,
                                                border: '2px solid #2196f3',
                                                transition: 'opacity 0.2s'
                                            }}
                                        />
                                        <Box
                                            className="zoom-overlay"
                                            sx={{
                                                position: 'absolute',
                                                top: 8,
                                                right: 8,
                                                backgroundColor: 'rgba(33, 150, 243, 0.8)',
                                                borderRadius: '50%',
                                                padding: 1,
                                                opacity: 0,
                                                transition: 'opacity 0.2s',
                                                display: 'flex',
                                                alignItems: 'center',
                                                justifyContent: 'center'
                                            }}
                                        >
                                            <ZoomIn sx={{ color: 'white', fontSize: 20 }} />
                                        </Box>
                                    </Box>

                                    {/* Detection Legend */}
                                    {results.rcnn.detections && results.rcnn.detections.length > 0 && (
                                        <Box sx={{ mt: 2, p: 2, backgroundColor: 'rgba(33, 150, 243, 0.1)', borderRadius: 2 }}>
                                            <Typography variant="subtitle2" gutterBottom sx={{ fontWeight: 'bold' }}>
                                                🎯 Detection Legend:
                                            </Typography>
                                            {results.rcnn.detections.map((detection, index) => (
                                                <Box key={index} sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 0.5 }}>
                                                    <Box
                                                        sx={{
                                                            width: 20,
                                                            height: 20,
                                                            borderRadius: '50%',
                                                            backgroundColor: 'rgba(255, 215, 0, 0.95)',
                                                            border: '2px solid rgba(0, 0, 0, 0.8)',
                                                            display: 'flex',
                                                            alignItems: 'center',
                                                            justifyContent: 'center',
                                                            fontSize: '12px',
                                                            fontWeight: 'bold'
                                                        }}
                                                    >
                                                        {index + 1}
                                                    </Box>
                                                    <Typography variant="body2">
                                                        <strong>Kidney Stone:</strong> {(detection.confidence * 100).toFixed(1)}% confidence
                                                    </Typography>
                                                </Box>
                                            ))}
                                        </Box>
                                    )}
                                </Box>
                            )}

                            {selectedFile && (
                                <Box sx={{ textAlign: 'center' }}>
                                    <Button
                                        variant="contained"
                                        size="large"
                                        onClick={handleAnalyze}
                                        disabled={loading}
                                        startIcon={<Psychology />}
                                    >
                                        {loading ? 'Analyzing...' : 'Analyze with AI Models'}
                                    </Button>
                                </Box>
                            )}

                            {loading && (
                                <Box sx={{ mt: 3 }}>
                                    <Typography variant="body2" gutterBottom>
                                        Processing with trained AI models...
                                    </Typography>
                                    <LinearProgress />
                                </Box>
                            )}

                            {error && (
                                <Alert severity="info" sx={{ mt: 2 }}>
                                    <strong>Development Mode:</strong> Backend connection failed.
                                    Showing demo results. Make sure your Flask API is running on port 5005.
                                </Alert>
                            )}
                        </Paper>
                    </Grid>

                    {/* Results Section */}
                    <Grid item xs={12} md={6}>
                        <Paper elevation={3} sx={{ p: 3, height: '100%' }}>
                            <Typography variant="h5" gutterBottom>
                                AI Analysis Results
                            </Typography>

                            {!results && !loading && (
                                <Box sx={{ textAlign: 'center', py: 8 }}>
                                    <Biotech sx={{ fontSize: 64, color: 'text.disabled', mb: 2 }} />
                                    <Typography variant="body1" color="text.secondary">
                                        Upload an image to see real-time AI detection results
                                    </Typography>
                                </Box>
                            )}

                            {results && (
                                <Grid container spacing={2}>
                                    {/* R-CNN Results */}
                                    <Grid item xs={12}>
                                        <Card>
                                            <CardContent>
                                                <Typography variant="h6" gutterBottom>
                                                    🎯 Faster R-CNN (Object Detection)
                                                </Typography>
                                                <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
                                                    <Chip
                                                        label={results.rcnn.detected ? 'Kidney Stone Detected' : 'No Detection'}
                                                        color={results.rcnn.detected ? 'error' : 'success'}
                                                        size="small"
                                                    />
                                                    <Typography variant="body2">
                                                        Confidence: {(results.rcnn.confidence * 100).toFixed(1)}%
                                                    </Typography>
                                                </Box>
                                                {results.rcnn.detections && (
                                                    <Typography variant="body2" color="text.secondary">
                                                        Detections: {results.rcnn.detections.length} object(s) found
                                                    </Typography>
                                                )}
                                                <Typography variant="body2" color="text.secondary">
                                                    Processing time: {results.rcnn.processingTime}s
                                                </Typography>
                                            </CardContent>
                                        </Card>
                                    </Grid>

                                    {/* AlexNet Results */}
                                    <Grid item xs={12}>
                                        <Card>
                                            <CardContent>
                                                <Typography variant="h6" gutterBottom>
                                                    🧠 AlexNet (Classification)
                                                </Typography>
                                                <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
                                                    <Chip
                                                        label={results.alexnet.detected ? 'Kidney Stone Present' : 'No Kidney Stone'}
                                                        color={results.alexnet.detected ? 'error' : 'success'}
                                                        size="small"
                                                    />
                                                    <Typography variant="body2">
                                                        Confidence: {(results.alexnet.confidence * 100).toFixed(1)}%
                                                    </Typography>
                                                </Box>
                                                <Typography variant="body2" color="text.secondary">
                                                    Processing time: {results.alexnet.processingTime}s
                                                </Typography>
                                            </CardContent>
                                        </Card>
                                    </Grid>

                                    {/* Summary */}
                                    <Grid item xs={12}>
                                        <Alert severity="success">
                                            <strong>Analysis Complete!</strong> Results from your trained models.
                                            Red bounding boxes show detected kidney stones with confidence scores.
                                        </Alert>
                                    </Grid>
                                </Grid>
                            )}
                        </Paper>
                    </Grid>
                </Grid>
            </div>

            {/* Image Modal */}
            <Dialog
                open={modalOpen}
                onClose={handleModalClose}
                maxWidth="lg"
                fullWidth
                PaperProps={{
                    sx: {
                        backgroundColor: 'rgba(0, 0, 0, 0.9)',
                        backdropFilter: 'blur(10px)',
                        maxHeight: '90vh',
                        margin: 2
                    }
                }}
            >
                <DialogTitle
                    sx={{
                        color: 'white',
                        textAlign: 'center',
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center'
                    }}
                >
                    <Typography variant="h6" component="span">
                        {modalImage.title}
                    </Typography>
                    <IconButton
                        onClick={handleModalClose}
                        sx={{ color: 'white' }}
                    >
                        <Close />
                    </IconButton>
                </DialogTitle>
                <DialogContent
                    sx={{
                        display: 'flex',
                        justifyContent: 'center',
                        alignItems: 'center',
                        p: 2,
                        backgroundColor: 'transparent'
                    }}
                >
                    {modalImage.src && (
                        <img
                            src={modalImage.src}
                            alt={modalImage.title}
                            style={{
                                maxWidth: '100%',
                                maxHeight: '70vh',
                                objectFit: 'contain',
                                borderRadius: 8,
                                boxShadow: '0 4px 20px rgba(255,255,255,0.1)'
                            }}
                        />
                    )}
                </DialogContent>
                <DialogActions sx={{ justifyContent: 'center', pb: 2 }}>
                    <Typography variant="body2" sx={{ color: 'rgba(255,255,255,0.7)' }}>
                        Click outside or press ESC to close
                    </Typography>
                </DialogActions>
            </Dialog>
        </Container>
    );
};

export default ModelDetection; 