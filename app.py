# app.py - Main Flask Application
from flask import Flask, render_template, request, jsonify, session
from datetime import datetime, timedelta
import json
import numpy as np
import pandas as pd
from collections import defaultdict
import os
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'restaurant_optimization_secret_key_2024'

# ============== DATA MODELS ==============
class LearningSystem:
    """Adaptive learning system that updates based on corrections"""
    
    def __init__(self):
        self.coefficients = {
            'weather_impact': -0.15,  # Rain reduces customers
            'day_of_week_weights': {
                'Monday': 0.85, 'Tuesday': 0.9, 'Wednesday': 0.95,
                'Thursday': 1.0, 'Friday': 1.3, 'Saturday': 1.4, 'Sunday': 1.1
            },
            'holiday_bump': 1.25,
            'seasonal_factors': {
                'Spring': 1.05, 'Summer': 1.15, 'Fall': 1.0, 'Winter': 0.9
            },
            'staff_efficiency': 0.92,  # Staff productivity factor
            'waste_penalty': 1.1  # Penalty for over-ordering
        }
        self.correction_history = []
        self.learning_rate = 0.1
        
    def apply_correction(self, prediction, actual, features):
        """Update coefficients based on prediction error"""
        error = actual - prediction
        correction = error * self.learning_rate
        
        # Update weather impact coefficient
        if features.get('weather') == 'rain':
            self.coefficients['weather_impact'] += correction * 0.01
            self.coefficients['weather_impact'] = max(-0.5, min(0, self.coefficients['weather_impact']))
        
        # Update day of week weights
        day = features.get('day_of_week')
        if day in self.coefficients['day_of_week_weights']:
            self.coefficients['day_of_week_weights'][day] += correction * 0.005
            self.coefficients['day_of_week_weights'][day] = max(0.5, min(2.0, 
                self.coefficients['day_of_week_weights'][day]))
        
        # Store correction for analysis
        self.correction_history.append({
            'date': datetime.now().isoformat(),
            'prediction': prediction,
            'actual': actual,
            'error': error,
            'features': features
        })
        
        # Save updated coefficients
        self.save_coefficients()
        
        return correction
    
    def save_coefficients(self):
        with open('coefficients.pkl', 'wb') as f:
            pickle.dump(self.coefficients, f)
    
    def load_coefficients(self):
        if os.path.exists('coefficients.pkl'):
            with open('coefficients.pkl', 'rb') as f:
                self.coefficients = pickle.load(f)

class CoverPredictor:
    """Predicts customer covers by hour"""
    
    def __init__(self, learning_system):
        self.learning_system = learning_system
        self.base_pattern = self._generate_base_pattern()
        
    def _generate_base_pattern(self):
        """Base hourly pattern for a typical day"""
        hours = list(range(11, 23))  # 11 AM to 10 PM
        pattern = {
            11: 0.1, 12: 0.4, 13: 0.7, 14: 0.5, 15: 0.2,
            16: 0.15, 17: 0.6, 18: 1.0, 19: 0.9, 20: 0.7, 21: 0.4, 22: 0.2
        }
        return pattern
    
    def predict_covers(self, date, weather, special_events=None):
        """Predict covers for each hour of the day"""
        day_name = date.strftime('%A')
        month = date.month
        
        # Determine season
        if month in [3,4,5]: season = 'Spring'
        elif month in [6,7,8]: season = 'Summer'
        elif month in [9,10,11]: season = 'Fall'
        else: season = 'Winter'
        
        # Base daily total (adjustable based on historical data)
        base_daily_total = 120
        
        # Apply coefficients
        day_weight = self.learning_system.coefficients['day_of_week_weights'][day_name]
        season_factor = self.learning_system.coefficients['seasonal_factors'][season]
        
        weather_factor = 1.0
        if weather == 'rain':
            weather_factor = 1 + self.learning_system.coefficients['weather_impact']
        
        holiday_factor = 1.0
        if special_events and 'holiday' in special_events:
            holiday_factor = self.learning_system.coefficients['holiday_bump']
        
        # Calculate total covers for the day
        total_covers = base_daily_total * day_weight * season_factor * weather_factor * holiday_factor
        total_covers = max(20, min(300, int(total_covers)))  # Clamp between 20 and 300
        
        # Distribute across hours
        hourly_covers = {}
        for hour, weight in self.base_pattern.items():
            hourly_covers[hour] = int(total_covers * weight / sum(self.base_pattern.values()))
        
        return hourly_covers, total_covers

class StaffScheduler:
    """Schedules staff based on predicted covers"""
    
    def __init__(self):
        self.roles = ['chef', 'line_cook', 'server', 'bartender', 'dishwasher', 'host']
        self.stations = {
            'grill': ['chef', 'line_cook'],
            'prep': ['line_cook'],
            'dining_room': ['server', 'host'],
            'bar': ['bartender', 'server'],
            'dish': ['dishwasher']
        }
        
        # Staff requirements per 20 covers by role
        self.staff_ratio = {
            'chef': 0.15,
            'line_cook': 0.3,
            'server': 0.4,
            'bartender': 0.1,
            'dishwasher': 0.12,
            'host': 0.08
        }
        
    def schedule_staff(self, hourly_covers):
        """Create staff schedule based on predicted covers"""
        schedule = {
            'chef': [],
            'line_cook': [],
            'server': [],
            'bartender': [],
            'dishwasher': [],
            'host': []
        }
        
        # Calculate total staff needed for peak hour
        peak_covers = max(hourly_covers.values())
        peak_hour = max(hourly_covers, key=hourly_covers.get)
        
        for role, ratio in self.staff_ratio.items():
            base_staff = max(1, int(np.ceil(peak_covers * ratio / 20)))
            
            # Shift scheduling (lunch, dinner, closing)
            shifts = []
            if peak_hour <= 15:  # Lunch peak
                shifts = [
                    {'start': 10, 'end': 15, 'staff': base_staff},  # Lunch
                    {'start': 16, 'end': 22, 'staff': base_staff * 0.6}  # Dinner
                ]
            else:  # Dinner peak
                shifts = [
                    {'start': 10, 'end': 14, 'staff': base_staff * 0.4},  # Lunch
                    {'start': 15, 'end': 22, 'staff': base_staff}  # Dinner
                ]
            
            schedule[role] = shifts
        
        return schedule, peak_covers

class IngredientManager:
    """Manages ingredient ordering with shelf life constraints"""
    
    def __init__(self):
        self.ingredients = {
            'vegetables': {'cost_per_unit': 12.5, 'shelf_life': 3, 'lead_time': 1, 'unit': 'kg', 'usage_per_cover': 0.25},
            'chicken': {'cost_per_unit': 8.0, 'shelf_life': 4, 'lead_time': 1, 'unit': 'kg', 'usage_per_cover': 0.2},
            # 'fish': {'cost_per_unit': 15.0, 'shelf_life': 2, 'lead_time': 1, 'unit': 'kg', 'usage_per_cover': 0.22},
            # 'vegetables': {'cost_per_unit': 4.0, 'shelf_life': 5, 'lead_time': 2, 'unit': 'kg', 'usage_per_cover': 0.3},
            # 'pasta': {'cost_per_unit': 2.5, 'shelf_life': 30, 'lead_time': 3, 'unit': 'kg', 'usage_per_cover': 0.15},
            # 'wine': {'cost_per_unit': 18.0, 'shelf_life': 60, 'lead_time': 2, 'unit': 'bottle', 'usage_per_cover': 0.25}
        }
        self.inventory = defaultdict(float)
        
    def calculate_order(self, predicted_covers, current_inventory):
        """Calculate optimal order quantities"""
        self.inventory = current_inventory
        order = {}
        
        for ingredient, info in self.ingredients.items():
            # Calculate required amount for predicted covers
            required = predicted_covers * info['usage_per_cover']
            
            # Account for shelf life - only order for days within shelf life
            days_to_cover = min(info['shelf_life'], 3)  # Order for max 3 days
            required_total = required * days_to_cover
            
            # Subtract current inventory
            # to_order = max(0, required_total - self.inventory[ingredient])
            current_stock = self.inventory.get(ingredient, 0)
            to_order = max(0, required_total - current_stock)
            
            # Round up to nearest practical unit
            if info['unit'] == 'kg':
                to_order = np.ceil(to_order * 2) / 2  # Round to 0.5kg
            else:
                to_order = np.ceil(to_order)
            
            order[ingredient] = {
                'quantity': to_order,
                'unit': info['unit'],
                'cost': to_order * info['cost_per_unit'],
                'shelf_life_days': info['shelf_life']
            }
        
        return order

# ============== DATA GENERATION ==============
def generate_sample_data():
    """Generate historical data for training"""
    data = []
    start_date = datetime(2024, 1, 1)
    
    for i in range(180):  # 6 months of data
        date = start_date + timedelta(days=i)
        day_name = date.strftime('%A')
        
        # Simulate actual covers with some randomness
        base = 100
        if day_name in ['Friday', 'Saturday']:
            base = 140
        elif day_name in ['Sunday']:
            base = 110
            
        # Seasonal variations
        if date.month in [6,7,8]:
            base *= 1.15
        elif date.month in [12,1,2]:
            base *= 0.85
            
        # Random weather impact
        weather = np.random.choice(['sunny', 'rain', 'cloudy'], p=[0.6, 0.2, 0.2])
        if weather == 'rain':
            base *= 0.85
            
        # Add noise
        actual_covers = int(base + np.random.normal(0, 15))
        actual_covers = max(20, min(300, actual_covers))
        
        data.append({
            'date': date,
            'day_of_week': day_name,
            'weather': weather,
            'actual_covers': actual_covers,
            'is_weekend': day_name in ['Saturday', 'Sunday']
        })
    
    return data

# ============== FLASK ROUTES ==============
learning_system = LearningSystem()
cover_predictor = CoverPredictor(learning_system)
staff_scheduler = StaffScheduler()
ingredient_manager = IngredientManager()

# Load or initialize learning system
if os.path.exists('coefficients.pkl'):
    learning_system.load_coefficients()
else:
    # Train on historical data
    historical_data = generate_sample_data()
    for record in historical_data[:100]:  # Use first 100 days for initial training
        features = {'day_of_week': record['day_of_week'], 'weather': record['weather']}
        pred, _ = cover_predictor.predict_covers(record['date'], record['weather'])
        total_pred = sum(pred.values())
        learning_system.apply_correction(total_pred, record['actual_covers'], features)

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Generate predictions for a specific date"""
    date_str = request.json.get('date')
    weather = request.json.get('weather', 'sunny')
    special_events = request.json.get('special_events', [])
    
    date = datetime.strptime(date_str, '%Y-%m-%d')
    
    # Predict covers
    hourly_covers, total_covers = cover_predictor.predict_covers(date, weather, special_events)
    
    # Schedule staff
    staff_schedule, peak_covers = staff_scheduler.schedule_staff(hourly_covers)
    
    # Calculate ingredient order
    current_inventory = request.json.get('inventory', {})
    ingredient_order = ingredient_manager.calculate_order(total_covers, current_inventory)
    
    # Calculate cost estimate
    staff_cost = calculate_staff_cost(staff_schedule)
    ingredient_cost = sum(item['cost'] for item in ingredient_order.values())
    total_cost = staff_cost + ingredient_cost
    
    # Revenue estimate
    avg_ticket = 35  # Average ticket per cover
    estimated_revenue = total_covers * avg_ticket
    estimated_profit = estimated_revenue - total_cost
    
    return jsonify({
        'success': True,
        'date': date_str,
        'total_covers': total_covers,
        'hourly_covers': hourly_covers,
        'staff_schedule': staff_schedule,
        'ingredient_order': ingredient_order,
        'peak_covers': peak_covers,
        'cost_estimate': {
            'staff_cost': round(staff_cost, 2),
            'ingredient_cost': round(ingredient_cost, 2),
            'total_cost': round(total_cost, 2),
            'estimated_revenue': round(estimated_revenue, 2),
            'estimated_profit': round(estimated_profit, 2)
        }
    })

@app.route('/feedback', methods=['POST'])
def feedback():
    """Accept corrections from managers and update model"""
    data = request.json
    date_str = data.get('date')
    predicted_covers = data.get('predicted_covers')
    actual_covers = data.get('actual_covers')
    weather = data.get('weather', 'sunny')
    notes = data.get('notes', '')
    
    date = datetime.strptime(date_str, '%Y-%m-%d')
    day_name = date.strftime('%A')
    
    features = {
        'day_of_week': day_name,
        'weather': weather,
        'notes': notes
    }
    
    # Apply correction to learning system
    correction = learning_system.apply_correction(predicted_covers, actual_covers, features)
    
    return jsonify({
        'success': True,
        'message': f'Correction applied. Prediction adjusted by {correction:.2f} covers',
        'new_coefficients': learning_system.coefficients
    })

@app.route('/analytics')
def analytics():
    """Return analytics and learning progress"""
    if len(learning_system.correction_history) > 0:
        errors = [abs(h['error']) for h in learning_system.correction_history]
        recent_errors = errors[-10:] if len(errors) > 10 else errors
        
        analytics_data = {
            'total_corrections': len(learning_system.correction_history),
            'avg_error': np.mean(errors) if errors else 0,
            'recent_avg_error': np.mean(recent_errors) if recent_errors else 0,
            'trend': 'improving' if len(errors) > 10 and np.mean(errors[-10:]) < np.mean(errors[:-10]) else 'stable',
            'coefficients': learning_system.coefficients,
            'correction_history': learning_system.correction_history[-20:]  # Last 20 corrections
        }
    else:
        analytics_data = {
            'total_corrections': 0,
            'avg_error': 0,
            'recent_avg_error': 0,
            'trend': 'no_data',
            'coefficients': learning_system.coefficients,
            'correction_history': []
        }
    
    return jsonify(analytics_data)

def calculate_staff_cost(staff_schedule):
    """Calculate total staff cost for the day"""
    hourly_wages = {
        'chef': 25,
        'line_cook': 18,
        'server': 12,
        'bartender': 15,
        'dishwasher': 14,
        'host': 13
    }
    
    total_cost = 0
    for role, shifts in staff_schedule.items():
        wage = hourly_wages[role]
        for shift in shifts:
            hours = shift['end'] - shift['start']
            staff_count = shift['staff']
            total_cost += wage * hours * staff_count
    
    return total_cost

if __name__ == '__main__':
    app.run(debug=True, port=5000)