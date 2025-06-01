import React from 'react';
import {
    Container,
    Typography,
    Paper,
    Grid,
    Card,
    CardContent,
    Box,
    LinearProgress,
} from '@mui/material';

const Performance = () => {
    // Mock performance data
    const performanceData = {
        rcnn: {
            accuracy: 87.2,
            precision: 89.1,
            recall: 85.3,
            f1: 87.2,
            mAP: 84.7
        },
        alexnet: {
            accuracy: 92.4,
            precision: 91.8,
            recall: 93.1,
            f1: 92.4
        },
        vitdetr: {
            accuracy: 94.1,
            precision: 93.7,
            recall: 94.5,
            f1: 94.1,
            mAP: 91.2
        }
    };

    const MetricCard = ({ title, value, color }) => (
        <Card elevation={2}>
            <CardContent>
                <Typography variant="h6" gutterBottom>
                    {title}
                </Typography>
                <Typography variant="h4" color={color} gutterBottom>
                    {value}%
                </Typography>
                <LinearProgress
                    variant="determinate"
                    value={value}
                    sx={{
                        height: 8,
                        borderRadius: 4,
                        '& .MuiLinearProgress-bar': {
                            backgroundColor: color === 'primary' ? '#2196f3' :
                                color === 'secondary' ? '#f50057' : '#4caf50'
                        }
                    }}
                />
            </CardContent>
        </Card>
    );

    return (
        <Container maxWidth="lg" sx={{ py: 4 }}>
            <div>
                <Typography variant="h3" component="h1" gutterBottom align="center">
                    Performance Analytics
                </Typography>
                <Typography variant="h6" color="text.secondary" align="center" sx={{ mb: 4 }}>
                    Training results and performance metrics for all models
                </Typography>

                <Grid container spacing={4}>
                    {/* Faster R-CNN Performance */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h4" gutterBottom color="primary">
                                Faster R-CNN Performance
                            </Typography>
                            <Grid container spacing={3}>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="Accuracy"
                                        value={performanceData.rcnn.accuracy}
                                        color="primary"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="Precision"
                                        value={performanceData.rcnn.precision}
                                        color="primary"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="Recall"
                                        value={performanceData.rcnn.recall}
                                        color="primary"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="F1-Score"
                                        value={performanceData.rcnn.f1}
                                        color="primary"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="mAP"
                                        value={performanceData.rcnn.mAP}
                                        color="primary"
                                    />
                                </Grid>
                            </Grid>
                        </Paper>
                    </Grid>

                    {/* AlexNet Performance */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h4" gutterBottom color="secondary">
                                AlexNet Performance
                            </Typography>
                            <Grid container spacing={3}>
                                <Grid item xs={12} sm={6} md={3}>
                                    <MetricCard
                                        title="Accuracy"
                                        value={performanceData.alexnet.accuracy}
                                        color="secondary"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={3}>
                                    <MetricCard
                                        title="Precision"
                                        value={performanceData.alexnet.precision}
                                        color="secondary"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={3}>
                                    <MetricCard
                                        title="Recall"
                                        value={performanceData.alexnet.recall}
                                        color="secondary"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={3}>
                                    <MetricCard
                                        title="F1-Score"
                                        value={performanceData.alexnet.f1}
                                        color="secondary"
                                    />
                                </Grid>
                            </Grid>
                        </Paper>
                    </Grid>

                    {/* ViT-DETR Performance */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h4" gutterBottom color="success.main">
                                ViT-DETR Performance
                            </Typography>
                            <Grid container spacing={3}>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="Accuracy"
                                        value={performanceData.vitdetr.accuracy}
                                        color="success"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="Precision"
                                        value={performanceData.vitdetr.precision}
                                        color="success"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="Recall"
                                        value={performanceData.vitdetr.recall}
                                        color="success"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="F1-Score"
                                        value={performanceData.vitdetr.f1}
                                        color="success"
                                    />
                                </Grid>
                                <Grid item xs={12} sm={6} md={2.4}>
                                    <MetricCard
                                        title="mAP"
                                        value={performanceData.vitdetr.mAP}
                                        color="success"
                                    />
                                </Grid>
                            </Grid>
                        </Paper>
                    </Grid>

                    {/* Performance Summary */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h5" gutterBottom>
                                Performance Summary
                            </Typography>
                            <Box sx={{ mt: 2 }}>
                                <Typography variant="body1" paragraph>
                                    <strong>Best Overall Performance:</strong> ViT-DETR achieves the highest accuracy at 94.1%
                                    with excellent precision and recall balance.
                                </Typography>
                                <Typography variant="body1" paragraph>
                                    <strong>Fastest Inference:</strong> AlexNet provides the quickest results at 0.3s per image
                                    while maintaining high accuracy of 92.4%.
                                </Typography>
                                <Typography variant="body1" paragraph>
                                    <strong>Most Balanced:</strong> Faster R-CNN offers good performance with precise localization
                                    capabilities for clinical applications.
                                </Typography>
                                <Typography variant="body1" paragraph>
                                    <strong>Training Time:</strong> ViT-DETR: 4.2 hours | Faster R-CNN: 3.1 hours | AlexNet: 1.8 hours
                                </Typography>
                            </Box>
                        </Paper>
                    </Grid>
                </Grid>
            </div>
        </Container>
    );
};

export default Performance; 