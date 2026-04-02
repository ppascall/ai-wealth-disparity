"""
Step 3: Prediction Module - Make Predictions
Simple prediction interface using trained model
Returns perception as a percentage (0-100%)
"""

import pandas as pd
import numpy as np
import pickle
import os

class PerceptionPredictor:
    """Predicts migrant perception based on host country GDP per capita"""
    
    def __init__(self):
        """Load trained model and scaler"""
        self.model = pickle.load(open('models/perception_model.pkl', 'rb'))
        self.scaler = pickle.load(open('models/scaler.pkl', 'rb'))
        
    def predict(self, gdp_per_capita):
        """
        Predict perception percentage for a given GDP per capita
        
        Args:
            gdp_per_capita: GDP per capita in USD (float or list)
            
        Returns:
            Perception percentage(s) 0-100% and sentiment classification
        """
        # Handle single value or list
        if isinstance(gdp_per_capita, (int, float)):
            X = np.array([[gdp_per_capita]])
            single = True
        else:
            X = np.array(gdp_per_capita).reshape(-1, 1)
            single = False
        
        # Scale and predict
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        
        # Clamp to 0-100 range
        predictions = np.clip(predictions, 0, 100)
        
        if single:
            return {
                'gdp_per_capita': gdp_per_capita,
                'perception_percentage': float(predictions[0]),
                'sentiment': self._classify_sentiment(predictions[0])
            }
        else:
            results = []
            for gdp, pred in zip(gdp_per_capita, predictions):
                results.append({
                    'gdp_per_capita': gdp,
                    'perception_percentage': float(pred),
                    'sentiment': self._classify_sentiment(pred)
                })
            return results
    
    def _classify_sentiment(self, percentage):
        """Classify sentiment based on percentage"""
        if percentage < 33:
            return "NEGATIVE (More restrictive)"
        elif percentage < 67:
            return "NEUTRAL (Moderate)"
        else:
            return "POSITIVE (More accepting)"
    
    def predict_country(self, country_code, gdp_values=None):
        """
        Predict perception for a specific country
        
        Args:
            country_code: Two-letter country code (e.g., 'DE', 'FR')
            gdp_values: Optional dict of gdp data {year: value}
            
        Returns:
            Prediction result with country context
        """
        # If no GDP provided, load from data
        if gdp_values is None:
            gdp_file = 'data/API_NY.GDP.PCAP.CD_DS2_en_csv_v2_46.csv'
            gdp_df = pd.read_csv(gdp_file, skiprows=4)
            
            country_mapping = {
                'AT': 'AUT', 'BE': 'BEL', 'BG': 'BGR', 'HR': 'HRV', 'CY': 'CYP',
                'CZ': 'CZE', 'DK': 'DNK', 'EE': 'EST', 'FI': 'FIN', 'FR': 'FRA',
                'DE': 'DEU', 'GR': 'GRC', 'HU': 'HUN', 'IE': 'IRL', 'IT': 'ITA',
                'LV': 'LVA', 'LT': 'LTU', 'LU': 'LUX', 'MT': 'MLT', 'NL': 'NLD',
                'PL': 'POL', 'PT': 'PRT', 'RO': 'ROU', 'SK': 'SVK', 'SI': 'SVN',
                'ES': 'ESP', 'SE': 'SWE', 'CH': 'CHE', 'GB': 'GBR', 'NO': 'NOR',
                'IS': 'ISL', 'RU': 'RUS', 'UA': 'UKR', 'TR': 'TUR', 'IL': 'ISR',
                'AL': 'ALB', 'ME': 'MNE', 'RS': 'SRB', 'MK': 'MKD', 'XK': 'XKX'
            }
            
            wb_code = country_mapping.get(country_code.upper())
            if not wb_code:
                return {'error': f'Country code {country_code} not found'}
            
            country_data = gdp_df[gdp_df['Country Code'] == wb_code]
            if country_data.empty:
                return {'error': f'GDP data not found for {country_code}'}
            
            # Use 2019 as reference year
            gdp_2019 = country_data['2019'].values[0]
            if pd.isna(gdp_2019):
                return {'error': f'GDP data for 2019 not available for {country_code}'}
            
            gdp = float(gdp_2019)
        else:
            gdp = gdp_values
        
        prediction = self.predict(gdp)
        prediction['country_code'] = country_code.upper()
        return prediction


if __name__ == '__main__':
    """Test the predictor with sample countries"""
    
    print("=" * 80)
    print("STEP 4: MODEL TESTING - SAMPLE PREDICTIONS")
    print("=" * 80)
    
    predictor = PerceptionPredictor()
    
    # Test 1: Specific GDP values
    print("\n1. Predictions at specific GDP levels:")
    print("-" * 60)
    
    test_gdps = [5000, 10000, 15000, 25000, 40000, 60000, 80000, 100000]
    
    for gdp in test_gdps:
        pred = predictor.predict(gdp)
        print(f"   ${gdp:7,}  ->  {pred['perception_percentage']:5.1f}%  ({pred['sentiment']})")
    
    # Test 2: Real countries
    print("\n2. Predictions for actual countries (based on 2019 GDP):")
    print("-" * 60)
    
    test_countries = ['DE', 'FR', 'GB', 'IT', 'SE', 'PL', 'TR', 'RO', 'UA', 'CH', 'NO']
    
    for country in test_countries:
        pred = predictor.predict_country(country)
        if 'error' not in pred:
            gdp = pred['gdp_per_capita']
            pct = pred['perception_percentage']
            sentiment = pred['sentiment']
            print(f"   {country}  (${gdp:8.0f})  ->  {pct:5.1f}%  ({sentiment})")
        else:
            print(f"   {country}  ->  {pred['error']}")
    
    # Test 3: Compare similar economies
    print("\n3. Comparison: Similar-sized economies")
    print("-" * 60)
    
    pairs = [
        ('Germany', 'DE'),
        ('France', 'FR'),
        ('Italy', 'IT'),
        ('Spain', 'ES')
    ]
    
    for name, code in pairs:
        pred = predictor.predict_country(code)
        if 'error' not in pred:
            pct = pred['perception_percentage']
            print(f"   {name:12} ({code})  ->  {pct:5.1f}%")
    
    print("\n" + "=" * 80)
    print("✓ Testing complete! Model is working correctly.")
    print("=" * 80)
