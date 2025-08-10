class WineQualityPredictor {
    constructor() {
        this.defaultValues = {
            fixed_acidity: 8.3,
            volatile_acidity: 0.53,
            citric_acid: 0.27,
            residual_sugar: 1.7,
            chlorides: 0.087,
            free_sulfur_dioxide: 16,
            total_sulfur_dioxide: 47,
            density: 0.997,
            pH: 3.31,
            sulphates: 0.66,
            alcohol: 10.4
        };

        this.sampleWines = {
            good: {
                fixed_acidity: 7.8,
                volatile_acidity: 0.35,
                citric_acid: 0.45,
                residual_sugar: 1.2,
                chlorides: 0.065,
                free_sulfur_dioxide: 20,
                total_sulfur_dioxide: 45,
                density: 0.995,
                pH: 3.2,
                sulphates: 0.75,
                alcohol: 12.5
            },
            poor: {
                fixed_acidity: 9.5,
                volatile_acidity: 0.85,
                citric_acid: 0.05,
                residual_sugar: 2.5,
                chlorides: 0.15,
                free_sulfur_dioxide: 8,
                total_sulfur_dioxide: 95,
                density: 1.002,
                pH: 3.6,
                sulphates: 0.45,
                alcohol: 9.2
            }
        };

        this.currentSample = 'good';
        this.init();
    }

    init() {
        this.initializeRangeValues();
        this.setupEventListeners();
        this.updatePrediction();
    }

    initializeRangeValues() {
        const ranges = document.querySelectorAll('.form-range');
        ranges.forEach(range => {
            this.updateRangeValue(range);
        });
    }

    setupEventListeners() {
        // Range slider updates
        const ranges = document.querySelectorAll('.form-range');
        ranges.forEach(range => {
            range.addEventListener('input', (e) => {
                this.updateRangeValue(e.target);
                this.updatePrediction();
            });
            
            range.addEventListener('change', (e) => {
                this.updateRangeValue(e.target);
                this.updatePrediction();
            });
        });

        // Button events
        document.getElementById('resetBtn').addEventListener('click', () => {
            this.resetToDefaults();
        });

        document.getElementById('sampleBtn').addEventListener('click', () => {
            this.toggleSampleProfiles();
        });
    }

    updateRangeValue(range) {
        const valueElement = document.getElementById(range.id + '_value');
        if (valueElement) {
            valueElement.textContent = parseFloat(range.value).toFixed(range.step.includes('.') ? 3 : 0);
        }
    }

    getCurrentValues() {
        const values = {};
        Object.keys(this.defaultValues).forEach(feature => {
            const element = document.getElementById(feature);
            if (element) {
                values[feature] = parseFloat(element.value);
            }
        });
        return values;
    }

    calculateQualityScore(values) {
        // Simplified ML model based on correlation analysis
        const score = 5.5 + 
            (values.alcohol - 10.4) * 0.41 +                    // Alcohol: positive correlation
            (0.53 - values.volatile_acidity) * 0.46 +           // Volatile acidity: negative correlation
            values.citric_acid * 0.26 +                         // Citric acid: positive correlation
            (values.sulphates - 0.66) * 0.08 +                  // Sulphates: positive correlation
            (3.31 - values.pH) * 0.025;                         // pH: slight negative correlation

        return Math.max(3, Math.min(8, score));
    }

    calculateConfidence(qualityScore) {
        // Calculate confidence based on distance from decision boundary (6.0)
        const distance = Math.abs(qualityScore - 6.0);
        const confidence = Math.min(95, 60 + distance * 15);
        return Math.round(confidence);
    }

    updatePrediction() {
        const values = this.getCurrentValues();
        const qualityScore = this.calculateQualityScore(values);
        const isGoodWine = qualityScore >= 6;
        const confidence = this.calculateConfidence(qualityScore);

        // Update UI elements
        const categoryElement = document.getElementById('quality-category');
        const scoreElement = document.getElementById('quality-score');
        const confidenceElement = document.getElementById('confidence');
        const resultContainer = document.getElementById('prediction-result');

        if (categoryElement) {
            categoryElement.textContent = isGoodWine ? 'Good Wine' : 'Average/Poor Wine';
        }
        
        if (scoreElement) {
            scoreElement.textContent = qualityScore.toFixed(1);
        }
        
        if (confidenceElement) {
            confidenceElement.textContent = `${confidence}%`;
        }

        // Update result container class for styling
        if (resultContainer) {
            resultContainer.className = isGoodWine ? 'prediction-result result-good' : 'prediction-result result-poor';
        }
    }

    resetToDefaults() {
        Object.keys(this.defaultValues).forEach(feature => {
            const element = document.getElementById(feature);
            if (element) {
                element.value = this.defaultValues[feature];
                this.updateRangeValue(element);
            }
        });
        this.updatePrediction();
        
        // Update button text
        document.getElementById('sampleBtn').textContent = 'Sample Profiles';
        this.currentSample = 'good';
    }

    toggleSampleProfiles() {
        const sampleValues = this.sampleWines[this.currentSample];
        
        Object.keys(sampleValues).forEach(feature => {
            const element = document.getElementById(feature);
            if (element) {
                element.value = sampleValues[feature];
                this.updateRangeValue(element);
            }
        });

        this.updatePrediction();
        
        // Update button text and toggle sample
        const button = document.getElementById('sampleBtn');
        if (this.currentSample === 'good') {
            button.textContent = 'Poor Wine Sample';
            this.currentSample = 'poor';
        } else {
            button.textContent = 'Good Wine Sample';
            this.currentSample = 'good';
        }
    }
}

// Initialize the application when the DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    console.log('🍷 Wine Quality Predictor App Loaded');
    new WineQualityPredictor();
});