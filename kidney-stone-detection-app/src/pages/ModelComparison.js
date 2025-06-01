import React from 'react';
import {
    Box,
    Container,
    Typography,
    Paper,
    Grid,
    Card,
    CardContent,
    Table,
    TableBody,
    TableCell,
    TableContainer,
    TableHead,
    TableRow,
    Chip,
} from '@mui/material';

const ModelComparison = () => {
    const modelData = [
        {
            metric: 'Architecture Type',
            rcnn: 'Two-stage Object Detection',
            alexnet: 'Convolutional Neural Network',
            vitdetr: 'Vision Transformer + DETR'
        },
        {
            metric: 'Task',
            rcnn: 'Object Detection + Localization',
            alexnet: 'Binary Classification',
            vitdetr: 'End-to-end Object Detection'
        },
        {
            metric: 'Parameters',
            rcnn: '~41M',
            alexnet: '~60M',
            vitdetr: '~120M'
        },
        {
            metric: 'Inference Time',
            rcnn: '1.2s',
            alexnet: '0.3s',
            vitdetr: '0.8s'
        },
        {
            metric: 'Accuracy',
            rcnn: '87%',
            alexnet: '92%',
            vitdetr: '94%'
        },
        {
            metric: 'GPU Memory',
            rcnn: '3.2GB',
            alexnet: '1.1GB',
            vitdetr: '4.5GB'
        }
    ];

    return (
        <Container maxWidth="lg" sx={{ py: 4 }}>
            <div>
                <Typography variant="h3" component="h1" gutterBottom align="center">
                    Model Comparison
                </Typography>
                <Typography variant="h6" color="text.secondary" align="center" sx={{ mb: 4 }}>
                    Compare the performance and characteristics of our AI models
                </Typography>

                <Grid container spacing={4}>
                    {/* Overview Cards */}
                    <Grid item xs={12} md={4}>
                        <Card elevation={3}>
                            <CardContent>
                                <Typography variant="h5" gutterBottom color="primary">
                                    Faster R-CNN
                                </Typography>
                                <Chip label="Object Detection" color="primary" size="small" sx={{ mb: 2 }} />
                                <Typography variant="body2" paragraph>
                                    Two-stage object detection model with ResNet-50 backbone.
                                    Provides precise localization with bounding boxes.
                                </Typography>
                                <Typography variant="body2" color="text.secondary">
                                    <strong>Best for:</strong> Precise localization and detailed analysis
                                </Typography>
                            </CardContent>
                        </Card>
                    </Grid>

                    <Grid item xs={12} md={4}>
                        <Card elevation={3}>
                            <CardContent>
                                <Typography variant="h5" gutterBottom color="secondary">
                                    AlexNet
                                </Typography>
                                <Chip label="Classification" color="secondary" size="small" sx={{ mb: 2 }} />
                                <Typography variant="body2" paragraph>
                                    Classic CNN architecture adapted for binary classification.
                                    Fast inference with good accuracy.
                                </Typography>
                                <Typography variant="body2" color="text.secondary">
                                    <strong>Best for:</strong> Quick screening and high-throughput analysis
                                </Typography>
                            </CardContent>
                        </Card>
                    </Grid>

                    <Grid item xs={12} md={4}>
                        <Card elevation={3}>
                            <CardContent>
                                <Typography variant="h5" gutterBottom color="success.main">
                                    ViT-DETR
                                </Typography>
                                <Chip label="Transformer" color="success" size="small" sx={{ mb: 2 }} />
                                <Typography variant="body2" paragraph>
                                    Modern Vision Transformer with DETR framework.
                                    State-of-the-art performance with attention mechanisms.
                                </Typography>
                                <Typography variant="body2" color="text.secondary">
                                    <strong>Best for:</strong> Highest accuracy and interpretable attention maps
                                </Typography>
                            </CardContent>
                        </Card>
                    </Grid>

                    {/* Detailed Comparison Table */}
                    <Grid item xs={12}>
                        <Paper elevation={3}>
                            <TableContainer>
                                <Table>
                                    <TableHead>
                                        <TableRow>
                                            <TableCell><strong>Metric</strong></TableCell>
                                            <TableCell><strong>Faster R-CNN</strong></TableCell>
                                            <TableCell><strong>AlexNet</strong></TableCell>
                                            <TableCell><strong>ViT-DETR</strong></TableCell>
                                        </TableRow>
                                    </TableHead>
                                    <TableBody>
                                        {modelData.map((row, index) => (
                                            <TableRow key={index}>
                                                <TableCell component="th" scope="row">
                                                    <strong>{row.metric}</strong>
                                                </TableCell>
                                                <TableCell>{row.rcnn}</TableCell>
                                                <TableCell>{row.alexnet}</TableCell>
                                                <TableCell>{row.vitdetr}</TableCell>
                                            </TableRow>
                                        ))}
                                    </TableBody>
                                </Table>
                            </TableContainer>
                        </Paper>
                    </Grid>

                    {/* Use Case Recommendations */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h5" gutterBottom>
                                Use Case Recommendations
                            </Typography>
                            <Grid container spacing={3}>
                                <Grid item xs={12} md={4}>
                                    <Box sx={{ textAlign: 'center' }}>
                                        <Typography variant="h6" color="primary" gutterBottom>
                                            Clinical Diagnosis
                                        </Typography>
                                        <Typography variant="body2">
                                            Use <strong>Faster R-CNN</strong> when you need precise localization
                                            and detailed analysis for clinical decision-making.
                                        </Typography>
                                    </Box>
                                </Grid>
                                <Grid item xs={12} md={4}>
                                    <Box sx={{ textAlign: 'center' }}>
                                        <Typography variant="h6" color="secondary" gutterBottom>
                                            Mass Screening
                                        </Typography>
                                        <Typography variant="body2">
                                            Use <strong>AlexNet</strong> for rapid screening of large volumes
                                            of images where speed is critical.
                                        </Typography>
                                    </Box>
                                </Grid>
                                <Grid item xs={12} md={4}>
                                    <Box sx={{ textAlign: 'center' }}>
                                        <Typography variant="h6" color="success.main" gutterBottom>
                                            Research & Analysis
                                        </Typography>
                                        <Typography variant="body2">
                                            Use <strong>ViT-DETR</strong> for research applications requiring
                                            highest accuracy and interpretable results.
                                        </Typography>
                                    </Box>
                                </Grid>
                            </Grid>
                        </Paper>
                    </Grid>
                </Grid>
            </div>
        </Container>
    );
};

export default ModelComparison; 