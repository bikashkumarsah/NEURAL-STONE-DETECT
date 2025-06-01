import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import { ThemeProvider, createTheme } from '@mui/material/styles';
import CssBaseline from '@mui/material/CssBaseline';

// Import components
import Navbar from './components/Navbar';
import Home from './pages/Home';
import ModelDetection from './pages/ModelDetection';
import ModelComparison from './pages/ModelComparison';
import Architecture from './pages/Architecture';
import Performance from './pages/Performance';
import About from './pages/About';

// Create theme
const theme = createTheme({
    palette: {
        primary: {
            main: '#2196f3',
            dark: '#1976d2',
            light: '#64b5f6',
        },
        secondary: {
            main: '#f50057',
            dark: '#c51162',
            light: '#ff5983',
        },
        background: {
            default: '#f5f5f5',
            paper: '#ffffff',
        },
        text: {
            primary: '#333333',
            secondary: '#666666',
        },
    },
    typography: {
        fontFamily: '"Roboto", "Helvetica", "Arial", sans-serif',
        h1: {
            fontSize: '2.5rem',
            fontWeight: 700,
            letterSpacing: '-0.01562em',
        },
        h2: {
            fontSize: '2rem',
            fontWeight: 600,
            letterSpacing: '-0.00833em',
        },
        h3: {
            fontSize: '1.75rem',
            fontWeight: 600,
            letterSpacing: '0em',
        },
        h4: {
            fontSize: '1.5rem',
            fontWeight: 600,
            letterSpacing: '0.00735em',
        },
        h5: {
            fontSize: '1.25rem',
            fontWeight: 500,
            letterSpacing: '0em',
        },
        h6: {
            fontSize: '1rem',
            fontWeight: 500,
            letterSpacing: '0.0075em',
        },
        body1: {
            fontSize: '1rem',
            lineHeight: 1.6,
        },
        body2: {
            fontSize: '0.875rem',
            lineHeight: 1.5,
        },
    },
    shape: {
        borderRadius: 12,
    },
    shadows: [
        'none',
        '0px 2px 4px rgba(0,0,0,0.1)',
        '0px 4px 8px rgba(0,0,0,0.12)',
        '0px 8px 16px rgba(0,0,0,0.14)',
        '0px 12px 24px rgba(0,0,0,0.16)',
        // ... add more shadows as needed
    ],
});

function App() {
    return (
        <ThemeProvider theme={theme}>
            <CssBaseline />
            <Router>
                <div
                    style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}
                >
                    <Navbar />
                    <Routes>
                        <Route path="/" element={<Home />} />
                        <Route path="/detection" element={<ModelDetection />} />
                        <Route path="/comparison" element={<ModelComparison />} />
                        <Route path="/architecture" element={<Architecture />} />
                        <Route path="/performance" element={<Performance />} />
                        <Route path="/about" element={<About />} />
                    </Routes>
                </div>
            </Router>
        </ThemeProvider>
    );
}

export default App; 