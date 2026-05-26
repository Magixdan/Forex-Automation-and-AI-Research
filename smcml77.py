from flask import Flask, request, jsonify
from datetime import datetime
import logging
from collections import deque
import MetaTrader5 as mt5
from threading import Lock, Thread
import sys
import time
import pandas as pd
import json
import numpy as np
import traceback
import pickle
import hashlib
import os
from datetime import timedelta
import math

# Try to import ML packages, but provide fallbacks
try:
    import tensorflow as tf
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available, using simplified ML")

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestRegressor
    import joblib
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("scikit-learn not available, using simplified scaling")

# Add this import
try:
    from structure_threshold_optimizer import StructureThresholdOptimizer
    STRUCTURE_OPTIMIZER_AVAILABLE = True
except ImportError:
    STRUCTURE_OPTIMIZER_AVAILABLE = False
    print("StructureThresholdOptimizer not available, using simple optimization")


if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

app = Flask(__name__)

# ANSI Color Codes for Console
class ColoredFormatter(logging.Formatter):
    """Custom formatter to add colors to console output"""
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    BOLD = '\033[1m'
    
    FORMATS = {
        logging.DEBUG: CYAN + '%(asctime)s - %(levelname)s - %(message)s' + RESET,
        logging.INFO: GREEN + '%(asctime)s - %(levelname)s - %(message)s' + RESET,
        logging.WARNING: YELLOW + '%(asctime)s - %(levelname)s - %(message)s' + RESET,
        logging.ERROR: RED + '%(asctime)s - %(levelname)s - %(message)s' + RESET,
        logging.CRITICAL: BOLD + RED + '%(asctime)s - %(levelname)s - %(message)s' + RESET
    }
    
    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)

console_handler = logging.StreamHandler()
console_handler.setFormatter(ColoredFormatter())
file_handler = logging.FileHandler('mt5_trading.log', encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

logging.basicConfig(
    level=logging.INFO,
    handlers=[file_handler, console_handler]
)

# ===== GLOBAL VARIABLES =====
mt5_lock = Lock()
learning_lock = Lock()  # Separate lock for learning operations
alert_history = deque(maxlen=100)
trade_history = deque(maxlen=100)
rejection_history = deque(maxlen=100)
closed_trades = deque(maxlen=200)
INITIAL_BALANCE = None
position_tracker = {}
daily_trades = 0
daily_pnl = 0.0
last_reset_date = datetime.now().date()
pending_learning_queue = []  # Queue for async learning

# ===== ML CONFIGURATION =====
ML_CONFIG = {
    'enabled': True,
    'model_path': 'ml_trading_model.h5',
    'scaler_path': 'ml_scaler.pkl',
    'features': [
        'mtf_score', 'zone_score', 'structure_score',
        'confidence_numeric', 'atr_value', 'price_volatility',
        'trend_strength', 'volume_ratio', 'market_regime'
    ],
    'train_on_new_data': True,
    'min_samples_for_training': 50,
    'retrain_every_n_trades': 50,
    'prediction_confidence_threshold': 0.7
}

# ===== GLOBAL STRUCTURE PERFORMANCE TRACKING =====
structure_history = {
    'internal_bos': {'wins': 0, 'trades': 0, 'confidence_levels': [], 'recent_trades': []},
    'internal_choch': {'wins': 0, 'trades': 0, 'confidence_levels': [], 'recent_trades': []},
    'swing_bos': {'wins': 0, 'trades': 0, 'confidence_levels': [], 'recent_trades': []},
    'swing_choch': {'wins': 0, 'trades': 0, 'confidence_levels': [], 'recent_trades': []},
    'order_block': {'wins': 0, 'trades': 0, 'confidence_levels': [], 'recent_trades': []},
    'equal_hl': {'wins': 0, 'trades': 0, 'confidence_levels': [], 'recent_trades': []},
    'fvg': {'wins': 0, 'trades': 0, 'confidence_levels': [], 'recent_trades': []}
}

# ===== ENHANCED SYMBOL-STRUCTURE PERFORMANCE TRACKING =====
symbol_structure_performance = {}

def get_symbol_structure_performance(symbol):
    """Get or initialize structure performance tracking for a symbol"""
    if symbol not in symbol_structure_performance:
        symbol_structure_performance[symbol] = {
            'internal_bos': {'wins': 0, 'trades': 0, 'total_profit': 0, 'win_rate': 0},
            'internal_choch': {'wins': 0, 'trades': 0, 'total_profit': 0, 'win_rate': 0},
            'swing_bos': {'wins': 0, 'trades': 0, 'total_profit': 0, 'win_rate': 0},
            'swing_choch': {'wins': 0, 'trades': 0, 'total_profit': 0, 'win_rate': 0},
            'order_block': {'wins': 0, 'trades': 0, 'total_profit': 0, 'win_rate': 0},
            'equal_hl': {'wins': 0, 'trades': 0, 'total_profit': 0, 'win_rate': 0},
            'fvg': {'wins': 0, 'trades': 0, 'total_profit': 0, 'win_rate': 0},
            'best_structures': [],
            'worst_structures': [],
            'last_updated': None,
            'total_trades': 0,
            'symbol': symbol
        }
    return symbol_structure_performance[symbol]

def update_symbol_structure_performance(symbol, structure, profit):
    """Update performance metrics for a specific structure on a symbol"""
    perf = get_symbol_structure_performance(symbol)
    
    if structure in perf:
        perf[structure]['trades'] += 1
        perf['total_trades'] += 1
        
        if profit > 0:
            perf[structure]['wins'] += 1
        
        perf[structure]['total_profit'] += profit
        
        if perf[structure]['trades'] > 0:
            perf[structure]['win_rate'] = perf[structure]['wins'] / perf[structure]['trades']
    
    perf['last_updated'] = datetime.now().isoformat()
    
    # Recalculate best and worst structures
    update_best_structures_for_symbol(symbol)

def update_best_structures_for_symbol(symbol, min_trades=5):
    """Identify the best and worst performing structures for a symbol - FIXED VERSION"""
    perf = get_symbol_structure_performance(symbol)
    
    structures = ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                  'order_block', 'equal_hl', 'fvg']
    
    structure_scores = []
    
    for struct in structures:
        if perf[struct]['trades'] >= min_trades:
            # Calculate a composite score (win rate * average profit per trade)
            win_rate = perf[struct]['win_rate']
            avg_profit = perf[struct]['total_profit'] / perf[struct]['trades'] if perf[struct]['trades'] > 0 else 0
            
            # Score: 70% based on win rate, 30% based on average profit (normalized)
            win_rate_score = win_rate * 100
            profit_score = (avg_profit / 100) * 30  # Assuming typical profits in $, adjust as needed
            
            total_score = win_rate_score + profit_score
            
            structure_scores.append({
                'structure': struct,
                'score': total_score,
                'win_rate': win_rate,
                'avg_profit': avg_profit,
                'trades': perf[struct]['trades']
            })
    
    # Sort by score
    structure_scores.sort(key=lambda x: x['score'], reverse=True)
    
    # CRITICAL FIX: Ensure no overlap between best and worst
    if len(structure_scores) >= 3:
        # Top 40% are best
        top_count = max(1, len(structure_scores) // 3)
        perf['best_structures'] = [s['structure'] for s in structure_scores[:top_count]]
        
        # Bottom 40% are worst (but EXCLUDE any that are already in best)
        bottom_count = max(1, len(structure_scores) // 3)
        worst_candidates = structure_scores[-bottom_count:]
        perf['worst_structures'] = [
            s['structure'] for s in worst_candidates 
            if s['structure'] not in perf['best_structures']  # ← CRITICAL: No overlap
        ]
    elif len(structure_scores) == 2:
        # Only 2 structures: best is top, worst is bottom
        perf['best_structures'] = [structure_scores[0]['structure']]
        perf['worst_structures'] = [structure_scores[1]['structure']]
    elif len(structure_scores) == 1:
        # Only 1 structure: it's best by default
        perf['best_structures'] = [structure_scores[0]['structure']]
        perf['worst_structures'] = []
    else:
        # No structures with enough data
        perf['best_structures'] = []
        perf['worst_structures'] = []
    
    # Log results
    if structure_scores:
        logging.info(f"📊 {symbol} - Structure Performance:")
        for i, s in enumerate(structure_scores[:3]):
            status = ""
            if s['structure'] in perf['best_structures']:
                status = "✅ BEST"
            elif s['structure'] in perf['worst_structures']:
                status = "⚠️ WORST"
            
            logging.info(f"  {i+1}. {s['structure']}: Score={s['score']:.1f}, WinRate={s['win_rate']:.1%}, AvgProfit={s['avg_profit']:.2f} {status}")
        
        # Log summary
        if perf['best_structures']:
            logging.info(f"  🎯 Best structures: {perf['best_structures']}")
        if perf['worst_structures']:
            logging.info(f"  ⚠️ Worst structures: {perf['worst_structures']}")

stats = {
    'total_alerts': 0,
    'total_trades': 0,
    'successful_trades': 0,
    'failed_trades': 0,
    'rejected_trades': 0,
    'trend_filter_rejects': 0,
    'zone_filter_rejects': 0,
    'structure_filter_rejects': 0,
    'bullish_trades': 0,
    'bearish_trades': 0,
    'total_profit': 0.0,
    'consecutive_losses': 0,
    'consecutive_wins': 0,
    'wins': 0,
    'losses': 0,
    'win_rate': 0.0,
    'profit_factor': 0.0,
    'high_confidence_wins': 0,
    'high_confidence_total': 0,
    'medium_confidence_wins': 0,
    'medium_confidence_total': 0,
    'low_confidence_wins': 0,
    'low_confidence_total': 0,
    'contrarian_wins': 0,
    'contrarian_total': 0,
    'mtf_score_distribution': {'VERY_HIGH': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0, 'VERY_LOW': 0},
    'zone_score_distribution': {'VERY_HIGH': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0, 'VERY_LOW': 0},
    'trade_types': {'DIRECTIONAL': 0, 'CONTRARIAN': 0, 'NEUTRAL': 0}
}

USE_SIMPLE_MODE = True

MT5_CONFIG = {
    'login': 123456789,
    'password': 'YourPassword',
    'server': 'Exness-MT5Trial',
    'path': r'C:\Program Files\MetaTrader 5\terminal64.exe'
}

TRADING_CONFIG = {
    'enabled': True,
    'risk_percent': 0.5,
    'default_symbol': 'BTCUSDm',
    'min_lot': 0.01,
    'max_lot': 10.0,
    'slippage': 10,
    'magic_number': 234567,
    'comment': 'SMC_MTF_V7_CONTRARIAN_AI_ML',
    'max_daily_trades': 999999,
    'max_open_positions': 5,
    'use_atr_stops': True,
    'atr_period': 14,
    'atr_multiplier_sl': 1.5,
    'atr_multiplier_tp': 3.0,
    'signal_timeframe': mt5.TIMEFRAME_M1,
    'trend_timeframe': mt5.TIMEFRAME_M15,
    'htf_trend_timeframe': mt5.TIMEFRAME_H1,
    
    # SMC Structure Trading Flags
    'trade_on_internal_bos': True,
    'trade_on_internal_choch': True,
    'trade_on_swing_bos': True,
    'trade_on_swing_choch': True,
    'trade_on_order_blocks': True,
    'trade_on_equal_hl': True,
    'trade_on_fvg': True,
    
    # Structure Priority Scoring
    'structure_scores': {
        'internal_bos': 30,
        'internal_choch': 28,
        'swing_bos': 35,
        'swing_choch': 32,
        'order_block': 25,
        'equal_hl': 15,
        'fvg': 20
    },
    
    # MTF Scoring Configuration
    'mtf_scoring': {
        'enabled': True,
        'weights': {
            'm15': 50,
            'h1': 35,
            'h4': 15
        },
        'sideways_multiplier': 0.5,
        'min_score_threshold': 50,
        'confidence_thresholds': {
            'VERY_HIGH': 85,
            'HIGH': 75,
            'MEDIUM': 60,
            'LOW': 45,
            'VERY_LOW': 0
        }
    },
   
   # Auto-close timer - SEPARATE FOR DIRECTIONAL AND CONTRARIAN
'enable_auto_close_timer': False,  # Enable/disable the timer
'auto_close_directional_hours': 4.0,  # Close directional trades after 1 hour
'auto_close_contrarian_hours': 1.0,  # Close contrarian trades after 2 hours
 
    # Zone Scoring Configuration
    'zone_scoring': {
        'enabled': True,
        'ideal_zone_bonus': 30,
        'good_zone_bonus': 15,
        'caution_zone_penalty': -20,
        'multiple_structure_bonus': 15,
        'contradictory_structure_penalty': -10,
        'equilibrium_proximity_bonus_close': 10,
        'equilibrium_proximity_bonus_near': 5,
        'proximity_threshold_close': 0.005,
        'proximity_threshold_near': 0.01
    },
    
    # Risk Management - CONTRARIAN STRATEGY
    'use_confidence_sizing': True,
    'risk_by_confidence': {
        'VERY_HIGH': 1.2,      # High confidence = larger position
        'HIGH': 1.0,           # Normal confidence = normal position
        'MEDIUM': 0.3,         # Medium confidence = smaller position
        'LOW': 0.5,            # Low confidence = medium position (contrarian)
        'VERY_LOW': 0.7        # Very low confidence = larger contrarian position
    },
    
    # CONTRARIAN TRADING LOGIC
    'contrarian_trading': {
        'enabled': True,
        'rules': {
            'VERY_HIGH': 'DIRECTIONAL',     # Follow signal direction
            'HIGH': 'DIRECTIONAL',          # Follow signal direction
            'MEDIUM': 'NEUTRAL',            # No trade or small trade
            'LOW': 'CONTRARIAN',            # Trade opposite direction
            'VERY_LOW': 'CONTRARIAN'        # Trade opposite direction
        },
        'contrarian_multiplier': 1.0,
        'max_contrarian_trades_per_day': 10
    },
    
    # Trade execution settings
    'allow_directional_trades': True,
    'allow_contrarian_trades': True,
    'allow_medium_confidence_trades': True,
    
    'use_mtf_sizing': True,
    'mtf_sizing_range': [0.7, 1.3],
    'use_zone_sizing': True,
    'zone_sizing_range': [0.8, 1.2],
    
    # ===== ML, TRAILING STOPS & PARTIAL PROFITS =====
    'use_trailing_stops': True,
    'trailing_start_r': 1.0,
    'trailing_distance_atr': 1.5,
    'use_partial_profits': True,
    'partial_exits': [
        {'at_r': 1.5, 'close_percent': 0.33},
        {'at_r': 2.5, 'close_percent': 0.33}
    ],
    'use_ml_predictions': True,
    
    # Safety Limits
    'max_drawdown_pct': 20.0,
    'max_consecutive_losses': 5,
    'daily_loss_limit_pct': 5.0,
    'reduce_risk_after_losses': True,
    
    'accept_all_alerts': False,
    'symbol_map': {
        'BTCUSD': 'BTCUSDm',
        'EURUSD': 'EURUSDm',
        'GBPUSD': 'GBPUSDm',
        'XAUUSD': 'XAUUSDm',
        'USDJPY': 'USDJPYm',
        'ETHUSD': 'ETHUSDm'
    },
    
    # Structure Auto-Management
    'structure_auto_management': {
        'enabled': True,
        'enable_threshold': 0.55,  # 55% win rate to enable
        'disable_threshold': 0.40,  # 40% win rate to disable
        'min_trades_for_decision': 10,
        'boost_multiplier': 1.5,    # Boost score for best structures
        'reduce_multiplier': 0.5,   # Reduce score for worst structures
        'update_frequency_hours': 24  # Check every 24 hours
    },
    
    # Self-learning configuration
    'self_learning': {
        'enabled': True,
        'memory_path': 'trading_memory.pkl',
        'optimize_every_n_trades': 50,
        'max_memory_size': 10000,
        'learning_rate': 0.05,
        'exploration_rate': 0.05,
        'min_trades_for_learning': 50,
        
        # Parameters to optimize
        'optimizable_params': {
            'structure_scores': True,
            'mtf_weights': True,
            'confidence_thresholds': True,
            'risk_by_confidence': True,
            'atr_multipliers': True,
            'contrarian_rules': True,
            'trailing_settings': True,
            'partial_profit_levels': True
        },
        
        # Learning strategies
        'strategies': {
            'gradient_ascent': True,
            'genetic_optimization': True,
            'pattern_matching': True,
            'reinforcement_learning': True,
            'ml_optimization': True
        },
        
        # Performance targets
        'targets': {
            'min_win_rate': 0.55,
            'max_drawdown': 0.15,
            'target_profit_factor': 1.5,
            'target_sharpe_ratio': 1.2,
            'target_average_rr': 2.0
        }
    }
}

# ===== PER-SYMBOL LEARNING CONFIGURATION =====

# Default parameters (used as template for new symbols)
DEFAULT_PARAMS = {
    'structure_scores': {
        'internal_bos': 30,
        'internal_choch': 28,
        'swing_bos': 35,
        'swing_choch': 32,
        'order_block': 25,
        'equal_hl': 15,
        'fvg': 20
    },
    'mtf_weights': {'m15': 50, 'h1': 35, 'h4': 15},
    'contrarian_rules': {
        'VERY_HIGH': 'DIRECTIONAL',
        'HIGH': 'DIRECTIONAL',
        'MEDIUM': 'NEUTRAL',
        'LOW': 'CONTRARIAN',
        'VERY_LOW': 'CONTRARIAN'
    },
    'risk_multiplier': 1.0,
    'atr_multiplier_sl': 1.5,
    'atr_multiplier_tp': 3.0,
    'trailing_start_r': 1.0,
    'trailing_distance_atr': 1.5
}

# Per-symbol learned parameters
SYMBOL_CONFIGS = {}

def get_symbol_config(symbol):
    """Get or create symbol-specific configuration"""
    if symbol not in SYMBOL_CONFIGS:
        SYMBOL_CONFIGS[symbol] = {
            **DEFAULT_PARAMS,
            'structure_scores': DEFAULT_PARAMS['structure_scores'].copy(),
            'mtf_weights': DEFAULT_PARAMS['mtf_weights'].copy(),
            'contrarian_rules': DEFAULT_PARAMS['contrarian_rules'].copy(),
            'trades_count': 0,
            'wins': 0,
            'losses': 0,
            'win_rate': 0.0,
            'total_profit': 0.0,
            'last_optimized': None,
            'symbol': symbol
        }
    return SYMBOL_CONFIGS[symbol]

# ===== SIMPLIFIED ML MODEL =====
class SimpleScaler:
    """Simple scaler implementation without scikit-learn"""
    
    def __init__(self):
        self.mean_ = None
        self.scale_ = None
    
    def fit(self, X):
        """Calculate mean and standard deviation"""
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self
    
    def transform(self, X):
        """Scale the data"""
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Scaler not fitted yet")
        return (X - self.mean_) / self.scale_
    
    def fit_transform(self, X):
        """Fit and transform"""
        self.fit(X)
        return self.transform(X)

class TradingMLModel:
    """Simplified ML model for optimizing SL/TP placement"""
    
    def __init__(self):
        self.model = None
        self.scaler = SimpleScaler()
        self.training_data = []
        self.is_trained = False
        
    def create_features(self, market_state, decision_data):
        """Create feature vector for ML prediction"""
        features = []
        
        def safe_get(obj, key, default=None):
            if isinstance(obj, dict):
                return obj.get(key, default)
            elif hasattr(obj, key):
                return getattr(obj, key, default)
            else:
                try:
                    return obj[key]
                except:
                    return default
        
        features.append(safe_get(decision_data, 'mtf_score', 50))
        features.append(safe_get(decision_data, 'zone_score', 50))
        features.append(safe_get(decision_data, 'structure_score', 25))
        
        confidence_map = {'VERY_HIGH': 95, 'HIGH': 80, 'MEDIUM': 65, 'LOW': 45, 'VERY_LOW': 30}
        confidence = safe_get(decision_data, 'final_confidence', 'MEDIUM')
        features.append(confidence_map.get(confidence, 65))
        
        try:
            symbol = safe_get(decision_data, 'symbol', TRADING_CONFIG['default_symbol'])
            atr = get_atr(symbol, TRADING_CONFIG['atr_period'], TRADING_CONFIG['trend_timeframe'])
            features.append(atr or 0)
            
            with mt5_lock:
                rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, 20)
            
            if rates is not None and len(rates) >= 10:
                df = pd.DataFrame(rates)
                closes = df['close'].values
                volatility = np.std(closes) / np.mean(closes) if np.mean(closes) > 0 else 0
                features.append(volatility * 100)
            else:
                features.append(0)
            
            trends = market_state.get('trends', {})
            trend_strength = 0
            for tf, trend in trends.items():
                if trend == 'uptrend' or trend == 'downtrend':
                    trend_strength += 1
            features.append(trend_strength)
            
            if rates is not None and len(rates) >= 2:
                df = pd.DataFrame(rates)
                current_volume = df['tick_volume'].iloc[-1] if 'tick_volume' in df.columns else 0
                avg_volume = df['tick_volume'].iloc[:-1].mean() if 'tick_volume' in df.columns else 0
                volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
                features.append(min(volume_ratio, 3))
            else:
                features.append(1)
            
            if rates is not None and len(rates) >= 50:
                df = pd.DataFrame(rates)
                price_changes = df['close'].diff().dropna()
                avg_change = price_changes.mean()
                std_change = price_changes.std()
                regime = 0 if std_change == 0 else abs(avg_change) / std_change
                features.append(min(regime, 2))
            else:
                features.append(0)
                
        except Exception as e:
            logging.warning(f"Error creating ML features: {e}")
            features.extend([0, 0, 0, 1, 0])
        
        return np.array(features).reshape(1, -1)
    
    def predict_sl_tp(self, market_state, decision_data, entry_price, direction):
        """Predict optimal SL and TP using ML or fallback"""
        if not ML_CONFIG['enabled'] or not self.is_trained:
            return self.get_default_sl_tp(entry_price, direction)
        
        try:
            features = self.create_features(market_state, decision_data)
            
            if len(self.training_data) > 0:
                similar_trades = self.find_similar_trades(features.flatten())
                
                if similar_trades:
                    sl_multipliers = []
                    tp_multipliers = []
                    
                    for trade in similar_trades:
                        if 'target' in trade:
                            sl_multipliers.append(trade['target'][0])
                            tp_multipliers.append(trade['target'][1])
                    
                    if sl_multipliers and tp_multipliers:
                        avg_sl_mult = np.mean(sl_multipliers)
                        avg_tp_mult = np.mean(tp_multipliers)
                        
                        symbol = decision_data.get('symbol', TRADING_CONFIG['default_symbol'])
                        atr = get_atr(symbol, TRADING_CONFIG['atr_period'], TRADING_CONFIG['trend_timeframe'])
                        
                        if atr and atr > 0:
                            if direction == 'buy':
                                sl = entry_price - (atr * avg_sl_mult)
                                tp = entry_price + (atr * avg_tp_mult)
                            else:
                                sl = entry_price + (atr * avg_sl_mult)
                                tp = entry_price - (atr * avg_tp_mult)
                            
                            if (direction == 'buy' and sl < entry_price and tp > entry_price) or \
                               (direction == 'sell' and sl > entry_price and tp < entry_price):
                                logging.info(f"ML predicted SL multiplier: {avg_sl_mult:.2f}, TP multiplier: {avg_tp_mult:.2f}")
                                return sl, tp
            
        except Exception as e:
            logging.warning(f"ML prediction failed: {e}")
        
        return self.get_default_sl_tp(entry_price, direction)
    
    def find_similar_trades(self, features, n=5):
        """Find similar trades based on feature similarity"""
        if not self.training_data:
            return []
        
        similarities = []
        for trade in self.training_data[-100:]:
            trade_features = trade['features']
            
            similarity = self.cosine_similarity(features, trade_features)
            similarities.append((similarity, trade))
        
        similarities.sort(key=lambda x: x[0], reverse=True)
        return [trade for _, trade in similarities[:n]]
    
    def cosine_similarity(self, a, b):
        """Calculate cosine similarity between two vectors"""
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0
        
        return dot_product / (norm_a * norm_b)
    
    def get_default_sl_tp(self, entry_price, direction):
        """Default SL/TP calculation"""
        if direction == 'buy':
            sl = entry_price * 0.98
            tp = entry_price * 1.03
        else:
            sl = entry_price * 1.02
            tp = entry_price * 0.97
        return sl, tp
    
    def add_training_sample(self, trade_result, market_state, decision_data):
        """Add completed trade to training data"""
        if not ML_CONFIG['enabled']:
            return
        
        try:
            entry_price = trade_result.get('entry_price', 0)
            exit_price = trade_result.get('exit_price', 0)
            profit = trade_result.get('profit', 0)
            direction = trade_result.get('direction', 'buy')
            atr = trade_result.get('atr', 0)
            
            if entry_price == 0 or exit_price == 0 or atr == 0:
                logging.warning(f"Skipping training sample - invalid prices or ATR")
                return
            
            features = self.create_features(market_state, decision_data)
            
            if features is None or features.size == 0:
                logging.warning("Skipping training sample - feature creation failed")
                return
            
            price_move = abs(exit_price - entry_price)
            
            if profit > 0:
                optimal_tp_multiplier = price_move / atr
                optimal_sl_multiplier = optimal_tp_multiplier / 2
            else:
                optimal_sl_multiplier = price_move / atr * 0.8
                optimal_tp_multiplier = optimal_sl_multiplier * 2
            
            optimal_sl_multiplier = max(0.5, min(5.0, optimal_sl_multiplier))
            optimal_tp_multiplier = max(1.0, min(10.0, optimal_tp_multiplier))
            
            training_sample = {
                'features': features.flatten().tolist(),
                'target': [optimal_sl_multiplier, optimal_tp_multiplier],
                'profit': profit,
                'timestamp': datetime.now().isoformat()
            }
            
            self.training_data.append(training_sample)
            logging.info(f"📊 Added training sample: profit={profit:.2f}")
            
            if len(self.training_data) >= ML_CONFIG['min_samples_for_training'] and \
               len(self.training_data) % ML_CONFIG['retrain_every_n_trades'] == 0:
                logging.info(f"🔄 Auto-training triggered at {len(self.training_data)} samples")
                self.train_model()
                
        except Exception as e:
            logging.error(f"❌ Error adding training sample: {e}")
    
    def train_model(self):
        """Train a simple linear regression model"""
        if len(self.training_data) < ML_CONFIG['min_samples_for_training']:
            logging.info(f"Not enough training data: {len(self.training_data)}/{ML_CONFIG['min_samples_for_training']}")
            return
        
        try:
            logging.info(f"🤖 Starting ML training with {len(self.training_data)} samples...")
            
            X = np.array([sample['features'] for sample in self.training_data])
            y = np.array([sample['target'] for sample in self.training_data])
            
            logging.info(f"Feature shape: {X.shape}, Target shape: {y.shape}")
            
            X_scaled = self.scaler.fit_transform(X)
            
            X_bias = np.c_[np.ones((X_scaled.shape[0], 1)), X_scaled]
            
            theta = np.linalg.inv(X_bias.T @ X_bias) @ X_bias.T @ y
            
            self.model = {
                'theta': theta,
                'scaler_mean': self.scaler.mean_,
                'scaler_scale': self.scaler.scale_
            }
            
            self.is_trained = True
            logging.info(f"✅ ML model trained successfully on {len(self.training_data)} samples")
            
            self.save_model()
            
        except Exception as e:
            logging.error(f"❌ Error training ML model: {e}")
    
    def predict_with_model(self, features):
        """Predict using trained model"""
        if not self.model:
            return None
        
        try:
            features_scaled = (features - self.model['scaler_mean']) / self.model['scaler_scale']
            features_bias = np.insert(features_scaled, 0, 1)
            prediction = features_bias @ self.model['theta']
            return prediction
            
        except Exception as e:
            logging.error(f"Prediction error: {e}")
            return None
    
    def save_model(self):
        """Save ML model to disk"""
        try:
            with open(ML_CONFIG['model_path'], 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'training_data': self.training_data[-100:],
                    'scaler': self.scaler
                }, f)
            logging.info("ML model saved")
        except Exception as e:
            logging.error(f"Error saving ML model: {e}")
    
    def load_model(self):
        """Load ML model from disk"""
        try:
            if os.path.exists(ML_CONFIG['model_path']):
                with open(ML_CONFIG['model_path'], 'rb') as f:
                    data = pickle.load(f)
                    self.model = data.get('model')
                    self.training_data = data.get('training_data', [])
                    self.scaler = data.get('scaler', SimpleScaler())
                    self.is_trained = self.model is not None
                logging.info("ML model loaded")
                
        except Exception as e:
            logging.warning(f"Error loading ML model: {e}")
            self.is_trained = False

# Initialize ML model
ml_model = TradingMLModel()
ml_model.load_model()

# ===== MFE/MAE TRACKING SYSTEM =====
class BestPriceTracker:
    """Tracks Maximum Favorable Excursion (MFE) and Maximum Adverse Excursion (MAE) for all trades"""
    
    def __init__(self):
        self.tracked_positions = {}
        self.completed_trades = []
        self.mfe_mae_stats = {
            'winners': {'mfe_avg': 0, 'mae_avg': 0, 'count': 0},
            'losers': {'mfe_avg': 0, 'mae_avg': 0, 'count': 0},
            'by_structure': {},
            'by_confidence': {},
            'by_timeframe': {}
        }
    
    def start_tracking(self, ticket, entry_price, direction, metadata):
        """Start tracking a position"""
        self.tracked_positions[ticket] = {
            'entry_price': entry_price,
            'direction': direction,
            'best_price': entry_price,
            'worst_price': entry_price,
            'mfe': 0,
            'mae': 0,
            'mfe_reached_at': None,
            'mae_reached_at': None,
            'metadata': metadata,
            'start_time': datetime.now(),
            'price_history': []
        }
        logging.info(f"📊 MFE/MAE tracking started for ticket {ticket}")
    
    def update_tracking(self, ticket, current_price, timestamp=None):
        """Update MFE/MAE tracking for an open position"""
        if ticket not in self.tracked_positions:
            return
        
        track_data = self.tracked_positions[ticket]
        entry = track_data['entry_price']
        direction = track_data['direction']
        
        if timestamp is None:
            timestamp = datetime.now()
        
        track_data['price_history'].append({
            'price': current_price,
            'timestamp': timestamp.isoformat()
        })
        
        if direction == 'buy':
            favorable_excursion = current_price - entry
            adverse_excursion = entry - current_price
        else:
            favorable_excursion = entry - current_price
            adverse_excursion = current_price - entry
        
        if favorable_excursion > track_data['mfe']:
            track_data['mfe'] = favorable_excursion
            track_data['best_price'] = current_price
            track_data['mfe_reached_at'] = timestamp
        
        if adverse_excursion > track_data['mae']:
            track_data['mae'] = adverse_excursion
            track_data['worst_price'] = current_price
            track_data['mae_reached_at'] = timestamp
    
    def finish_tracking(self, ticket, exit_price, profit, exit_reason='unknown'):
        """Finish tracking and analyze the trade"""
        if ticket not in self.tracked_positions:
            logging.warning(f"Ticket {ticket} not found in tracking")
            return None
        
        track_data = self.tracked_positions[ticket]
        entry = track_data['entry_price']
        direction = track_data['direction']
        
        if direction == 'buy':
            final_excursion = exit_price - entry
        else:
            final_excursion = entry - exit_price
        
        is_winner = profit > 0
        
        mfe_efficiency = (final_excursion / track_data['mfe']) if track_data['mfe'] > 0 else 0
        gave_back_ratio = (track_data['mfe'] - final_excursion) / track_data['mfe'] if track_data['mfe'] > 0 else 0
        
        completed_trade = {
            'ticket': ticket,
            'entry_price': entry,
            'exit_price': exit_price,
            'direction': direction,
            'profit': profit,
            'is_winner': is_winner,
            'mfe': track_data['mfe'],
            'mae': track_data['mae'],
            'best_price': track_data['best_price'],
            'worst_price': track_data['worst_price'],
            'mfe_reached_at': track_data['mfe_reached_at'].isoformat() if track_data['mfe_reached_at'] else None,
            'mae_reached_at': track_data['mae_reached_at'].isoformat() if track_data['mae_reached_at'] else None,
            'final_excursion': final_excursion,
            'mfe_efficiency': mfe_efficiency,
            'gave_back_ratio': gave_back_ratio,
            'exit_reason': exit_reason,
            'duration': (datetime.now() - track_data['start_time']).total_seconds(),
            'metadata': track_data['metadata'],
            'timestamp': datetime.now().isoformat()
        }
        
        self.completed_trades.append(completed_trade)
        
        self._update_statistics(completed_trade)
        
        del self.tracked_positions[ticket]
        
        self._log_trade_insights(completed_trade)
        
        return completed_trade
    
    def _update_statistics(self, trade):
        """Update MFE/MAE statistics"""
        try:
            category = 'winners' if trade.get('is_winner', False) else 'losers'
            
            # Ensure the category exists in mfe_mae_stats
            if category not in self.mfe_mae_stats:
                self.mfe_mae_stats[category] = {'mfe_avg': 0, 'mae_avg': 0, 'count': 0}
            
            stats = self.mfe_mae_stats[category]
            count = stats.get('count', 0)
            mfe_avg = stats.get('mfe_avg', 0)
            mae_avg = stats.get('mae_avg', 0)
            
            # Update averages
            new_count = count + 1
            stats['mfe_avg'] = (mfe_avg * count + trade.get('mfe', 0)) / new_count
            stats['mae_avg'] = (mae_avg * count + trade.get('mae', 0)) / new_count
            stats['count'] = new_count
            
            # Update by structure
            structure = trade.get('metadata', {}).get('structure', 'unknown')
            
            if 'by_structure' not in self.mfe_mae_stats:
                self.mfe_mae_stats['by_structure'] = {}
            
            if structure not in self.mfe_mae_stats['by_structure']:
                self.mfe_mae_stats['by_structure'][structure] = {
                    'winners': {'mfe': [], 'mae': [], 'count': 0},
                    'losers': {'mfe': [], 'mae': [], 'count': 0}
                }
            
            struct_stats = self.mfe_mae_stats['by_structure'][structure][category]
            struct_stats['mfe'].append(trade.get('mfe', 0))
            struct_stats['mae'].append(trade.get('mae', 0))
            struct_stats['count'] += 1
            
            # Update by confidence
            confidence = trade.get('metadata', {}).get('confidence', 'MEDIUM')
            
            if 'by_confidence' not in self.mfe_mae_stats:
                self.mfe_mae_stats['by_confidence'] = {}
            
            if confidence not in self.mfe_mae_stats['by_confidence']:
                self.mfe_mae_stats['by_confidence'][confidence] = {
                    'winners': {'mfe': [], 'mae': [], 'count': 0},
                    'losers': {'mfe': [], 'mae': [], 'count': 0}
                }
            
            conf_stats = self.mfe_mae_stats['by_confidence'][confidence][category]
            conf_stats['mfe'].append(trade.get('mfe', 0))
            conf_stats['mae'].append(trade.get('mae', 0))
            conf_stats['count'] += 1
            
        except Exception as e:
            logging.error(f"Error updating MFE/MAE statistics: {e}")
            logging.error(traceback.format_exc())
    
    def _log_trade_insights(self, trade):
        """Log insights from the trade"""
        if trade['is_winner']:
            logging.info(f"✅ WINNER Analysis - Ticket {trade['ticket']}")
            logging.info(f"   MFE: {trade['mfe']:.5f} | MAE: {trade['mae']:.5f}")
            logging.info(f"   MFE Efficiency: {trade['mfe_efficiency']:.2%}")
            logging.info(f"   Gave Back: {trade['gave_back_ratio']:.2%}")
            
            if trade['gave_back_ratio'] > 0.5:
                logging.warning(f"   ⚠️ Gave back >50% of MFE")
        else:
            logging.info(f"❌ LOSER Analysis - Ticket {trade['ticket']}")
            logging.info(f"   MFE: {trade['mfe']:.5f} | MAE: {trade['mae']:.5f}")
            
            if trade['mfe'] > abs(trade['profit']) * 1.5:
                logging.warning(f"   ⚠️ Had significant MFE but still lost")
            
            if trade['mae'] > abs(trade['profit']) * 2:
                logging.warning(f"   ⚠️ Large MAE - SL might be too wide")
    
    def get_optimization_insights(self):
        """Get insights for parameter optimization"""
        insights = {
            'sl_recommendations': {},
            'tp_recommendations': {},
            'trailing_recommendations': {},
            'structure_insights': {}
        }
        
        if len(self.completed_trades) < 20:
            return insights
        
        try:
            # Separate winners and losers
            winners = [t for t in self.completed_trades if t.get('is_winner', False)]
            losers = [t for t in self.completed_trades if not t.get('is_winner', True)]
            
            # Analyze losers with MFE
            losers_with_mfe = [t for t in losers if t.get('mfe', 0) > 0]
            
            if losers_with_mfe:
                avg_loser_mfe = np.mean([t.get('mfe', 0) for t in losers_with_mfe])
                avg_loser_mae = np.mean([t.get('mae', 0) for t in losers])
                
                if avg_loser_mfe > avg_loser_mae:
                    insights['sl_recommendations']['action'] = 'TIGHTEN'
                    insights['sl_recommendations']['reason'] = f'Losers had avg MFE {avg_loser_mfe:.5f} > MAE {avg_loser_mae:.5f}'
                    insights['sl_recommendations']['suggested_multiplier'] = 0.9
            
            # Analyze winners giving back profits
            winners_gave_back = [t for t in winners if t.get('gave_back_ratio', 0) > 0.4]
            
            if winners_gave_back:
                avg_gave_back = np.mean([t.get('gave_back_ratio', 0) for t in winners_gave_back])
                
                insights['trailing_recommendations']['action'] = 'ENABLE_OR_TIGHTEN'
                insights['trailing_recommendations']['reason'] = f'Winners gave back {avg_gave_back:.1%} on average'
                insights['trailing_recommendations']['suggested_start_r'] = 0.8
            
            # Analyze TP efficiency
            if winners:
                winners_with_efficiency = [t for t in winners if 'mfe_efficiency' in t]
                if winners_with_efficiency:
                    avg_mfe_efficiency = np.mean([t.get('mfe_efficiency', 0) for t in winners_with_efficiency])
                    
                    if avg_mfe_efficiency < 0.6:
                        insights['tp_recommendations']['action'] = 'WIDEN'
                        insights['tp_recommendations']['reason'] = f'Only capturing {avg_mfe_efficiency:.1%} of MFE'
                        insights['tp_recommendations']['suggested_multiplier'] = 1.2
                    elif avg_mfe_efficiency > 0.9:
                        insights['tp_recommendations']['action'] = 'OPTIMAL'
                        insights['tp_recommendations']['reason'] = f'Capturing {avg_mfe_efficiency:.1%} of MFE'
            
            # Analyze by structure - FIXED to handle missing 'by_structure' key
            if 'by_structure' in self.mfe_mae_stats and isinstance(self.mfe_mae_stats['by_structure'], dict):
                for structure, stats in self.mfe_mae_stats['by_structure'].items():
                    # Ensure stats has the correct structure
                    if not isinstance(stats, dict):
                        continue
                    
                    winners_stats = stats.get('winners', {})
                    losers_stats = stats.get('losers', {})
                    
                    winner_count = winners_stats.get('count', 0) if isinstance(winners_stats, dict) else 0
                    loser_count = losers_stats.get('count', 0) if isinstance(losers_stats, dict) else 0
                    
                    if winner_count + loser_count >= 10:
                        win_rate = winner_count / (winner_count + loser_count) if (winner_count + loser_count) > 0 else 0
                        
                        # Get MFE/MAE averages safely
                        avg_winner_mfe = 0
                        avg_winner_mae = 0
                        avg_loser_mfe = 0
                        avg_loser_mae = 0
                        
                        if winner_count > 0 and isinstance(winners_stats, dict):
                            winner_mfe_list = winners_stats.get('mfe', [])
                            winner_mae_list = winners_stats.get('mae', [])
                            if winner_mfe_list:
                                avg_winner_mfe = np.mean(winner_mfe_list)
                            if winner_mae_list:
                                avg_winner_mae = np.mean(winner_mae_list)
                        
                        if loser_count > 0 and isinstance(losers_stats, dict):
                            loser_mfe_list = losers_stats.get('mfe', [])
                            loser_mae_list = losers_stats.get('mae', [])
                            if loser_mfe_list:
                                avg_loser_mfe = np.mean(loser_mfe_list)
                            if loser_mae_list:
                                avg_loser_mae = np.mean(loser_mae_list)
                        
                        insights['structure_insights'][structure] = {
                            'win_rate': win_rate,
                            'avg_winner_mfe': avg_winner_mfe,
                            'avg_winner_mae': avg_winner_mae,
                            'avg_loser_mfe': avg_loser_mfe,
                            'avg_loser_mae': avg_loser_mae,
                            'sample_size': winner_count + loser_count
                        }
        
        except Exception as e:
            logging.error(f"Error generating optimization insights: {e}")
            logging.error(traceback.format_exc())
        
        return insights
    
    def get_statistics(self):
        """Get comprehensive MFE/MAE statistics"""
        return {
            'overall': self.mfe_mae_stats,
            'active_tracking': len(self.tracked_positions),
            'completed_trades': len(self.completed_trades),
            'recent_trades': self.completed_trades[-20:] if self.completed_trades else []
        }
# Initialize best price tracker
best_price_tracker = BestPriceTracker()

# ===== TRAILING STOP AND PARTIAL PROFIT MANAGER =====
# ===== FIXED AUTO-CLOSE TIMER FOR TRAILING STOP MANAGER =====

class TrailingStopManager:
    """Manages trailing stops and partial profit taking for open positions"""
    
    def __init__(self):
        self.trailing_positions = {}
        self.partial_exits = {}
        self.trade_open_times = {}

    def check_auto_close_timer(self, position):
        """Check if position should be auto-closed based on time and trade type - FIXED VERSION"""
        if not TRADING_CONFIG.get('enable_auto_close_timer', False):
            return
        
        try:
            ticket = position.ticket
            
            # Get open time
            if ticket not in self.trade_open_times:
                # If we don't have the time, use position open time
                self.trade_open_times[ticket] = datetime.fromtimestamp(position.time)
            
            open_time = self.trade_open_times[ticket]
            current_time = datetime.now()
            time_elapsed = (current_time - open_time).total_seconds() / 3600  # Convert to hours
            
            # Get trade type from position_tracker
            trade_type = position_tracker.get(ticket, {}).get('trade_type', 'DIRECTIONAL')
            
            # Get appropriate time limit based on trade type
            if trade_type == 'CONTRARIAN':
                time_limit = TRADING_CONFIG['auto_close_contrarian_hours']
            else:
                time_limit = TRADING_CONFIG['auto_close_directional_hours']
            
            # Check if time limit exceeded
            if time_elapsed >= time_limit:
                logging.info(f"⏰ Auto-closing {trade_type} position {ticket} after {time_elapsed:.2f} hours (limit: {time_limit}h)")
                
                # Close the position using the improved method
                success = self.close_position_safely(position, f"AUTO_CLOSE_{trade_type}_{time_elapsed:.1f}h")
                
                if success:
                    logging.info(f"✅ {trade_type} position {ticket} auto-closed successfully")
                    # Clean up tracking
                    if ticket in self.trade_open_times:
                        del self.trade_open_times[ticket]
                    if ticket in position_tracker:
                        del position_tracker[ticket]
                else:
                    logging.error(f"❌ Failed to auto-close {trade_type} position {ticket}")
                    # Don't remove from tracking - will retry next cycle
                    
        except Exception as e:
            logging.error(f"Error in auto-close timer for position {position.ticket}: {e}")
            logging.error(traceback.format_exc())

    def close_position_safely(self, position, comment="AUTO_CLOSE"):
        """Safely close a position with proper error handling"""
        try:
            symbol = position.symbol
            ticket = position.ticket
            volume = position.volume
            
            # Determine order type (opposite of position)
            if position.type == mt5.ORDER_TYPE_BUY:
                order_type = mt5.ORDER_TYPE_SELL
                direction = 'buy'
            else:
                order_type = mt5.ORDER_TYPE_BUY
                direction = 'sell'
            
            # Get current price
            with mt5_lock:
                tick = mt5.symbol_info_tick(symbol)
            
            if not tick:
                logging.error(f"No tick data for {symbol}")
                return False
            
            # Use correct price based on direction
            price = tick.bid if direction == 'buy' else tick.ask
            
            # Get symbol info for filling mode
            with mt5_lock:
                symbol_info = mt5.symbol_info(symbol)
            
            if not symbol_info:
                logging.error(f"No symbol info for {symbol}")
                return False
            
            # Determine filling type
            filling_type = symbol_info.filling_mode
            if filling_type & 0x01:  # FOK
                type_filling = mt5.ORDER_FILLING_FOK
            elif filling_type & 0x02:  # IOC
                type_filling = mt5.ORDER_FILLING_IOC
            else:
                type_filling = mt5.ORDER_FILLING_RETURN
            
            # Create close request
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "position": ticket,
                "symbol": symbol,
                "volume": volume,
                "type": order_type,
                "price": price,
                "deviation": TRADING_CONFIG['slippage'],
                "magic": TRADING_CONFIG['magic_number'],
                "comment": comment[:31],  # MT5 comment limit
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": type_filling,
            }
            
            logging.info(f"Closing position {ticket}: {symbol} {volume} lots @ {price}")
            
            # Send order
            with mt5_lock:
                result = mt5.order_send(request)
            
            if result is None:
                logging.error(f"order_send returned None for position {ticket}")
                with mt5_lock:
                    error = mt5.last_error()
                logging.error(f"MT5 Error: {error}")
                return False
            
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                logging.info(f"✅ Position {ticket} closed successfully")
                logging.info(f"   Close price: {result.price}")
                logging.info(f"   Order: {result.order}")
                return True
            else:
                logging.error(f"❌ Close failed for {ticket}: {result.retcode} - {result.comment}")
                
                # Handle specific error codes
                if result.retcode == 10004:  # TRADE_RETCODE_REQUOTE
                    logging.warning("Requote - retrying with updated price...")
                    return self.close_position_with_retry(position, comment)
                elif result.retcode == 10006:  # TRADE_RETCODE_REJECT
                    logging.error("Trade rejected by broker")
                elif result.retcode == 10013:  # TRADE_RETCODE_INVALID_REQUEST
                    logging.error("Invalid request - check parameters")
                elif result.retcode == 10014:  # TRADE_RETCODE_INVALID_VOLUME
                    logging.error(f"Invalid volume: {volume}")
                elif result.retcode == 10015:  # TRADE_RETCODE_INVALID_PRICE
                    logging.error(f"Invalid price: {price}")
                elif result.retcode == 10019:  # TRADE_RETCODE_NO_MONEY
                    logging.error("Insufficient funds")
                
                return False
                
        except Exception as e:
            logging.error(f"Exception closing position {position.ticket}: {e}")
            logging.error(traceback.format_exc())
            return False
    
    def close_position_with_retry(self, position, comment, max_retries=3):
        """Retry closing position with fresh price data"""
        for attempt in range(max_retries):
            try:
                logging.info(f"Retry {attempt + 1}/{max_retries} for position {position.ticket}")
                
                # Small delay to get fresh price
                import time
                time.sleep(0.5)
                
                # Try closing again
                if self.close_position_safely(position, comment):
                    return True
                    
            except Exception as e:
                logging.error(f"Retry {attempt + 1} failed: {e}")
        
        logging.error(f"All {max_retries} retries failed for position {position.ticket}")
        return False

    def update_trailing_stop(self, position):
        """Update trailing stop for a position"""
        ticket = position.ticket
        symbol = position.symbol
        direction = 'buy' if position.type == mt5.ORDER_TYPE_BUY else 'sell'
        entry = position.price_open
        current = position.price_current
        current_sl = position.sl
        atr = get_atr(symbol, TRADING_CONFIG['atr_period'], TRADING_CONFIG['trend_timeframe'])
        
        if not atr or atr <= 0:
            return
        
        with mt5_lock:
            symbol_info = mt5.symbol_info(symbol)
        
        if not symbol_info:
            return
        
        if ticket not in self.trailing_positions:
            self.trailing_positions[ticket] = {
                'entry_price': entry,
                'best_price': entry,
                'trailing_activated': False,
                'last_sl': current_sl,
                'partial_exits_taken': 0
            }
        
        pos_data = self.trailing_positions[ticket]
        
        if direction == 'buy':
            if current > pos_data['best_price']:
                pos_data['best_price'] = current
        else:
            if current < pos_data['best_price']:
                pos_data['best_price'] = current
        
        profit_atr = abs(pos_data['best_price'] - entry) / atr
        should_trail = profit_atr >= TRADING_CONFIG['trailing_start_r']
        
        if should_trail and not pos_data['trailing_activated']:
            pos_data['trailing_activated'] = True
            logging.info(f"Trailing stop activated for ticket {ticket}")
        
        new_sl = current_sl
        
        if pos_data['trailing_activated']:
            trailing_distance = atr * TRADING_CONFIG['trailing_distance_atr']
            
            if direction == 'buy':
                new_sl = pos_data['best_price'] - trailing_distance
                new_sl = max(new_sl, entry)
            else:
                new_sl = pos_data['best_price'] + trailing_distance
                new_sl = min(new_sl, entry)
            
            if (direction == 'buy' and new_sl > current_sl) or \
               (direction == 'sell' and new_sl < current_sl):
                
                if abs(new_sl - current_sl) > symbol_info.point * 10:
                    request = {
                        "action": mt5.TRADE_ACTION_SLTP,
                        "position": ticket,
                        "sl": new_sl,
                        "tp": position.tp
                    }
                    with mt5_lock:
                        result = mt5.order_send(request)
                    
                    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                        pos_data['last_sl'] = new_sl
                        logging.info(f"Trailing stop updated for {ticket}: {current_sl:.5f} -> {new_sl:.5f}")
    
    def check_partial_profits(self, position):
        """Check and execute partial profit taking"""
        if not TRADING_CONFIG['use_partial_profits']:
            return
        
        ticket = position.ticket
        symbol = position.symbol
        direction = 'buy' if position.type == mt5.ORDER_TYPE_BUY else 'sell'
        entry = position.price_open
        current = position.price_current
        volume = position.volume
        
        atr = get_atr(symbol, TRADING_CONFIG['atr_period'], TRADING_CONFIG['trend_timeframe'])
        if not atr or atr <= 0:
            return
        
        profit_atr = abs(current - entry) / atr
        
        if ticket not in self.partial_exits:
            self.partial_exits[ticket] = {
                'exits_taken': [],
                'remaining_volume': volume
            }
        
        exit_data = self.partial_exits[ticket]
        
        for exit_config in TRADING_CONFIG['partial_exits']:
            exit_r = exit_config['at_r']
            exit_percent = exit_config['close_percent']
            exit_key = f"r{exit_r}"
            
            if exit_key in exit_data['exits_taken']:
                continue
            
            if profit_atr >= exit_r:
                with mt5_lock:
                    symbol_info = mt5.symbol_info(symbol)
                
                if symbol_info:
                    close_volume = volume * exit_percent
                    close_volume = max(symbol_info.volume_min, close_volume)
                    close_volume = min(close_volume, exit_data['remaining_volume'] - symbol_info.volume_min)
                    
                    if close_volume >= symbol_info.volume_min:
                        result = self.execute_partial_close(ticket, symbol, direction, close_volume)
                        
                        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                            exit_data['exits_taken'].append(exit_key)
                            exit_data['remaining_volume'] -= close_volume
                            logging.info(f"Partial profit taken at R{exit_r} for ticket {ticket}: {close_volume} lots")
    
    def execute_partial_close(self, ticket, symbol, direction, volume):
        """Execute partial position close"""
        order_type = mt5.ORDER_TYPE_SELL if direction == 'buy' else mt5.ORDER_TYPE_BUY
        
        with mt5_lock:
            tick = mt5.symbol_info_tick(symbol)
        
        if not tick:
            return None
        
        price = tick.ask if direction == 'buy' else tick.bid
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": ticket,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": price,
            "deviation": TRADING_CONFIG['slippage'],
            "magic": TRADING_CONFIG['magic_number'],
            "comment": f"PARTIAL_{ticket}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        with mt5_lock:
            return mt5.order_send(request)

# Initialize trailing stop manager
trailing_manager = TrailingStopManager()

# ===== MARKET REGIME DETECTION SYSTEM =====
class MarketRegimeDetector:
    """Detects market conditions to adapt strategy dynamically"""
    
    def __init__(self):
        # Regime definitions with parameter adjustments
        self.regimes = {
            'trending_up': {
                'atr_mult_sl': 1.2,      # Wider stops in trends
                'atr_mult_tp': 1.3,      # Bigger targets in trends
                'confidence_adj': 1.1,    # Boost confidence in trends
                'risk_adj': 1.0,
                'description': 'Strong uptrend - Follow momentum'
            },
            'trending_down': {
                'atr_mult_sl': 1.2,
                'atr_mult_tp': 1.3,
                'confidence_adj': 1.1,
                'risk_adj': 1.0,
                'description': 'Strong downtrend - Follow momentum'
            },
            'ranging': {
                'atr_mult_sl': 0.8,      # Tighter stops in ranges
                'atr_mult_tp': 0.9,      # Smaller targets in ranges
                'confidence_adj': 0.85,   # Reduce confidence in chop
                'risk_adj': 0.8,         # Reduce risk in ranges
                'description': 'Ranging market - Mean reversion'
            },
            'high_volatility': {
                'atr_mult_sl': 1.5,      # Much wider stops
                'atr_mult_tp': 1.6,
                'confidence_adj': 0.8,    # Reduce confidence
                'risk_adj': 0.7,         # Reduce risk significantly
                'description': 'High volatility - Caution advised'
            },
            'low_volatility': {
                'atr_mult_sl': 0.9,
                'atr_mult_tp': 1.0,
                'confidence_adj': 1.0,
                'risk_adj': 0.9,
                'description': 'Low volatility - Normal conditions'
            },
            'breakout': {
                'atr_mult_sl': 1.3,      # Wider stops for breakouts
                'atr_mult_tp': 1.5,      # Big targets for breakouts
                'confidence_adj': 1.2,    # High confidence in breakouts
                'risk_adj': 1.1,         # Can increase risk slightly
                'description': 'Breakout detected - High potential'
            }
        }
        
        self.symbol_regimes = {}  # Cache per symbol
        self.regime_history = {}  # Track regime changes
        
        logging.info("✅ MarketRegimeDetector initialized")
    
    def detect_regime(self, symbol, lookback=50):
        """
        Detect current market regime for a symbol
        Returns: (regime_name, regime_params, regime_data)
        """
        try:
            # Get historical data
            with mt5_lock:
                rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, lookback)
            
            if rates is None or len(rates) < lookback:
                logging.warning(f"Insufficient data for regime detection: {symbol}")
                return 'unknown', {}, {}
            
            df = pd.DataFrame(rates)
            
            # === METRIC 1: VOLATILITY ===
            returns = df['close'].pct_change().dropna()
            current_volatility = returns.std() * np.sqrt(24)  # Annualized
            
            # Calculate rolling volatility for context
            rolling_volatility = returns.rolling(window=20).std().mean() * np.sqrt(24)
            
            # === METRIC 2: TREND STRENGTH ===
            ema_20 = df['close'].ewm(span=20, adjust=False).mean()
            ema_50 = df['close'].ewm(span=50, adjust=False).mean()
            
            current_price = df['close'].iloc[-1]
            trend_strength = abs((ema_20.iloc[-1] - ema_50.iloc[-1]) / ema_50.iloc[-1])
            
            # Trend direction
            is_uptrend = ema_20.iloc[-1] > ema_50.iloc[-1]
            
            # === METRIC 3: RANGE DETECTION ===
            recent_high = df['high'].tail(20).max()
            recent_low = df['low'].tail(20).min()
            range_size = (recent_high - recent_low) / recent_low
            range_position = (current_price - recent_low) / (recent_high - recent_low) if recent_high > recent_low else 0.5
            
            # === METRIC 4: ATR for context ===
            atr = self._calculate_atr(df, period=14)
            atr_pct = atr / current_price if current_price > 0 else 0
            
            # === METRIC 5: BREAKOUT DETECTION ===
            is_near_high = current_price >= recent_high * 0.995
            is_near_low = current_price <= recent_low * 1.005
            is_breakout = is_near_high or is_near_low
            
            # === METRIC 6: MOMENTUM ===
            roc = (df['close'].iloc[-1] - df['close'].iloc[-10]) / df['close'].iloc[-10] if len(df) >= 10 else 0
            strong_momentum = abs(roc) > 0.02  # 2% move in 10 bars
            
            # === REGIME DETERMINATION LOGIC ===
            regime = 'unknown'
            confidence = 0  # How confident are we in this regime?
            
            # Priority 1: Breakout (highest priority)
            if is_breakout and current_volatility > rolling_volatility * 1.2:
                regime = 'breakout'
                confidence = 0.9
                
            # Priority 2: High Volatility
            elif current_volatility > 0.03 or current_volatility > rolling_volatility * 1.5:
                regime = 'high_volatility'
                confidence = 0.85
                
            # Priority 3: Low Volatility
            elif current_volatility < 0.01:
                regime = 'low_volatility'
                confidence = 0.8
                
            # Priority 4: Strong Trend
            elif trend_strength > 0.02 and strong_momentum:
                if is_uptrend:
                    regime = 'trending_up'
                else:
                    regime = 'trending_down'
                confidence = 0.85
                
            # Priority 5: Ranging (default)
            elif range_size < 0.05 and trend_strength < 0.01:
                regime = 'ranging'
                confidence = 0.75
            
            # If still unknown, default to low volatility
            else:
                regime = 'low_volatility'
                confidence = 0.6
            
            # === REGIME DATA ===
            regime_data = {
                'regime': regime,
                'confidence': confidence,
                'volatility': float(current_volatility),
                'volatility_percentile': float(current_volatility / (rolling_volatility + 0.0001)),
                'trend_strength': float(trend_strength),
                'is_uptrend': bool(is_uptrend),
                'range_position': float(range_position),
                'range_size': float(range_size),
                'atr': float(atr),
                'atr_pct': float(atr_pct),
                'momentum': float(roc),
                'is_breakout': bool(is_breakout),
                'timestamp': datetime.now().isoformat()
            }
            
            # === CACHE RESULT ===
            self.symbol_regimes[symbol] = regime_data
            
            # Track regime changes
            if symbol not in self.regime_history:
                self.regime_history[symbol] = []
            
            # Check if regime changed
            if len(self.regime_history[symbol]) > 0:
                last_regime = self.regime_history[symbol][-1]['regime']
                if last_regime != regime:
                    logging.info(f"🔄 {symbol} REGIME CHANGE: {last_regime} → {regime}")
            
            self.regime_history[symbol].append({
                'regime': regime,
                'timestamp': datetime.now().isoformat()
            })
            
            # Keep only last 100 regime records
            if len(self.regime_history[symbol]) > 100:
                self.regime_history[symbol] = self.regime_history[symbol][-100:]
            
            # === GET REGIME PARAMETERS ===
            regime_params = self.regimes.get(regime, {})
            
            # === LOGGING ===
            logging.info(f"📊 {symbol} Regime: {regime.upper()} (confidence: {confidence:.0%})")
            logging.info(f"   Vol={current_volatility:.4f} ({regime_data['volatility_percentile']:.2f}x avg), Trend={trend_strength:.4f}, Range={range_size:.2%}")
            logging.info(f"   Adjustments: SL={regime_params.get('atr_mult_sl', 1.0):.2f}x, TP={regime_params.get('atr_mult_tp', 1.0):.2f}x, Conf={regime_params.get('confidence_adj', 1.0):.2f}x")
            
            return regime, regime_params, regime_data
            
        except Exception as e:
            logging.error(f"Regime detection error for {symbol}: {e}")
            logging.error(traceback.format_exc())
            return 'unknown', {}, {}
    
    def _calculate_atr(self, df, period=14):
        """Calculate Average True Range from dataframe"""
        try:
            tr_list = []
            for i in range(1, len(df)):
                high_low = df['high'].iloc[i] - df['low'].iloc[i]
                high_close = abs(df['high'].iloc[i] - df['close'].iloc[i-1])
                low_close = abs(df['low'].iloc[i] - df['close'].iloc[i-1])
                tr = max(high_low, high_close, low_close)
                tr_list.append(tr)
            
            if len(tr_list) >= period:
                return np.mean(tr_list[-period:])
            else:
                return np.mean(tr_list) if tr_list else 0
                
        except Exception as e:
            logging.error(f"ATR calculation error: {e}")
            return 0
    
    def get_cached_regime(self, symbol):
        """Get cached regime data for symbol"""
        if symbol not in self.symbol_regimes:
            return None
        
        # Check if cache is stale (older than 1 hour)
        cached = self.symbol_regimes[symbol]
        cached_time = datetime.fromisoformat(cached['timestamp'])
        
        if datetime.now() - cached_time > timedelta(hours=1):
            logging.info(f"⚠️ {symbol} regime cache stale, re-detecting...")
            return None
        
        return cached
    
    def apply_regime_adjustments(self, base_params, regime_name, symbol):
        """
        Apply regime-based adjustments to trading parameters
        Returns: adjusted_params dict
        """
        if regime_name not in self.regimes:
            logging.warning(f"Unknown regime: {regime_name}, using base params")
            return base_params.copy()
        
        regime_adj = self.regimes[regime_name]
        adjusted = base_params.copy()
        
        # Adjust ATR multipliers
        if 'atr_multiplier_sl' in adjusted and 'atr_mult_sl' in regime_adj:
            old_sl = adjusted['atr_multiplier_sl']
            adjusted['atr_multiplier_sl'] = old_sl * regime_adj['atr_mult_sl']
            logging.info(f"   📏 SL multiplier: {old_sl:.2f} → {adjusted['atr_multiplier_sl']:.2f} ({regime_name})")
        
        if 'atr_multiplier_tp' in adjusted and 'atr_mult_tp' in regime_adj:
            old_tp = adjusted['atr_multiplier_tp']
            adjusted['atr_multiplier_tp'] = old_tp * regime_adj['atr_mult_tp']
            logging.info(f"   🎯 TP multiplier: {old_tp:.2f} → {adjusted['atr_multiplier_tp']:.2f} ({regime_name})")
        
        # Confidence adjustment (for scoring)
        if 'confidence_adj' in regime_adj:
            adjusted['confidence_adjustment'] = regime_adj['confidence_adj']
        
        # Risk adjustment
        if 'risk_adj' in regime_adj:
            adjusted['risk_adjustment'] = regime_adj['risk_adj']
        
        return adjusted
    
    def get_regime_stats(self):
        """Get statistics about detected regimes"""
        stats = {
            'symbols_tracked': len(self.symbol_regimes),
            'current_regimes': {},
            'regime_distribution': {}
        }
        
        for symbol, data in self.symbol_regimes.items():
            regime = data['regime']
            stats['current_regimes'][symbol] = {
                'regime': regime,
                'confidence': data.get('confidence', 0),
                'description': self.regimes.get(regime, {}).get('description', 'Unknown')
            }
            
            stats['regime_distribution'][regime] = stats['regime_distribution'].get(regime, 0) + 1
        
        return stats

# Initialize regime detector
regime_detector = MarketRegimeDetector()
logging.info("✅ Market Regime Detection system initialized")

# ===== LEARNING SYSTEM CLASSES =====

class TradingMemory:
    """Stores and learns from trading experiences"""
    
    def __init__(self, memory_path='trading_memory.pkl'):
        self.memory_path = memory_path
        self.trades = []
        self.param_history = []
        self.performance_history = []
        self.state_action_rewards = []
        self.mfe_mae_data = []
        self.load_memory()
        
    def save_memory(self):
        """Save memory to disk"""
        try:
            mfe_data = {
                'completed_trades': best_price_tracker.completed_trades,
                'mfe_mae_stats': best_price_tracker.mfe_mae_stats
            }
            
            with open(self.memory_path, 'wb') as f:
                pickle.dump({
                    'trades': self.trades[-TRADING_CONFIG['self_learning']['max_memory_size']:],
                    'param_history': self.param_history,
                    'performance_history': self.performance_history,
                    'state_action_rewards': self.state_action_rewards[-1000:],
                    'mfe_mae_data': mfe_data,
                    'symbol_configs': SYMBOL_CONFIGS,  # ← ADD THIS
                    'symbol_structure_performance': symbol_structure_performance  # ← ADD THIS
                }, f)
            logging.info(f"Memory saved: {len(self.trades)} trades, {len(mfe_data['completed_trades'])} MFE/MAE trades")
        except Exception as e:
            logging.error(f"Error saving memory: {e}")
    
    def load_memory(self):
        """Load memory from disk"""
        global SYMBOL_CONFIGS, symbol_structure_performance  # ← ADD THIS
        
        try:
            if os.path.exists(self.memory_path):
                with open(self.memory_path, 'rb') as f:
                    data = pickle.load(f)
                    self.trades = data.get('trades', [])
                    self.param_history = data.get('param_history', [])
                    self.performance_history = data.get('performance_history', [])
                    self.state_action_rewards = data.get('state_action_rewards', [])
                    
                    # Load symbol configs
                    loaded_configs = data.get('symbol_configs', {})
                    if loaded_configs:
                        SYMBOL_CONFIGS.update(loaded_configs)  # ← ADD THIS
                        logging.info(f"Loaded configs for {len(loaded_configs)} symbols")
                    
                    # Load symbol structure performance
                    loaded_structure_perf = data.get('symbol_structure_performance', {})
                    if loaded_structure_perf:
                        symbol_structure_performance.update(loaded_structure_perf)  # ← ADD THIS
                        logging.info(f"Loaded structure performance for {len(loaded_structure_perf)} symbols")
                    
                    mfe_data = data.get('mfe_mae_data', {})
                    
                    if mfe_data:
                        best_price_tracker.completed_trades = mfe_data.get('completed_trades', [])
                        best_price_tracker.mfe_mae_stats = mfe_data.get('mfe_mae_stats', {})
                        
                        with mt5_lock:
                            positions = mt5.positions_get()
                        
                        for pos in positions:
                            for trade in self.trades[-50:]:
                                if trade.get('trade_data', {}).get('ticket') == pos.ticket:
                                    metadata = {
                                        'structure': trade.get('trade_data', {}).get('structure_name', 'unknown'),
                                        'confidence': trade.get('trade_data', {}).get('final_confidence', 'MEDIUM'),
                                        'trade_type': trade.get('trade_data', {}).get('trade_type', 'DIRECTIONAL')
                                    }
                                    direction = 'buy' if pos.type == mt5.ORDER_TYPE_BUY else 'sell'
                                    best_price_tracker.start_tracking(
                                        ticket=pos.ticket,
                                        entry_price=pos.price_open,
                                        direction=direction,
                                        metadata=metadata
                                    )
                                    break
                
                logging.info(f"Memory loaded: {len(self.trades)} trades, {len(best_price_tracker.completed_trades)} MFE/MAE trades")
        except Exception as e:
            logging.info(f"Starting with fresh memory: {e}")
    
    def add_trade(self, trade_data, market_state, parameters_used, result):
        """Add a trade to memory with context"""
        memory_entry = {
            'timestamp': datetime.now().isoformat(),
            'trade_data': trade_data,
            'market_state': market_state,
            'parameters': parameters_used,
            'result': result,
            'reward': self.calculate_reward(result, parameters_used),
            'hash': self.create_state_hash(market_state, parameters_used)
        }
        self.trades.append(memory_entry)
        
        # Save after each trade
        self.save_memory()
    
    def calculate_reward(self, result, parameters):
        """Calculate reward for reinforcement learning"""
        reward = 0
        
        if result.get('profit', 0) > 0:
            reward += result['profit'] * 100
            
            if result.get('risk_reward_ratio', 0) > 1.5:
                reward += 50
            
            confidence = parameters.get('confidence', 'MEDIUM')
            if confidence in ['HIGH', 'VERY_HIGH'] and result['profit'] > 0:
                reward += 30
        else:
            reward -= abs(result.get('profit', 0)) * 100
            
            if abs(result.get('profit', 0)) < parameters.get('risk_amount', 0) * 0.5:
                reward += 20
        
        return reward
    
    def create_state_hash(self, market_state, parameters):
        """Create hash for quick state lookup"""
        state_str = f"{market_state}{parameters}"
        return hashlib.md5(state_str.encode()).hexdigest()
    
    def get_similar_trades(self, current_state, n=10):
        """Find similar past trades"""
        similar = []
        for trade in self.trades[-100:]:
            similarity = self.calculate_state_similarity(
                current_state, 
                trade['market_state']
            )
            if similarity > 0.7:
                similar.append((similarity, trade))
        
        similar.sort(key=lambda x: x[0], reverse=True)
        return [trade for _, trade in similar[:n]]
    
    def calculate_state_similarity(self, state1, state2):
        """Calculate similarity between two market states"""
        score = 0
        total = 0
        
        if 'trends' in state1 and 'trends' in state2:
            for tf in ['m15', 'h1', 'h4']:
                if state1['trends'].get(tf) == state2['trends'].get(tf):
                    score += 1
                total += 1
        
        if 'structures' in state1 and 'structures' in state2:
            common = len(set(state1['structures']) & set(state2['structures']))
            total_structures = len(set(state1['structures']) | set(state2['structures']))
            if total_structures > 0:
                score += common / total_structures
        
        return score / max(total, 1)

class SelfLearningEngine:
    """Main self-learning engine for trading optimization"""
    
    def __init__(self, trading_memory):
        self.memory = trading_memory
        self.optimization_rounds = 0
        
    def should_optimize(self):
        """Check if it's time to optimize"""
        if not TRADING_CONFIG['self_learning']['enabled']:
            return False
        
        if len(self.memory.trades) < TRADING_CONFIG['self_learning']['min_trades_for_learning']:
            return False
        
        return (len(self.memory.trades) % TRADING_CONFIG['self_learning']['optimize_every_n_trades'] == 0)
    
    def optimize_parameters(self):
        """Main optimization method"""
        if not self.should_optimize():
            return
        
        if len(self.memory.trades) < 50:
            logging.info("❌ Not enough trades for optimization (need 50+)")
            return
        
        logging.info(f"🚀 Starting parameter optimization round {self.optimization_rounds + 1}")
        
        recent_trades = self.memory.trades[-100:]
        if len(recent_trades) < 50:
            logging.info("❌ Not enough recent trades for optimization")
            return
        
        optimizations = []
        
        if TRADING_CONFIG['self_learning']['strategies']['gradient_ascent']:
            opt = self.gradient_ascent_optimization(recent_trades)
            if opt:
                optimizations.append(opt)
        
        if TRADING_CONFIG['self_learning']['strategies']['genetic_optimization']:
            opt = self.genetic_optimization(recent_trades)
            if opt:
                optimizations.append(opt)
        
        if TRADING_CONFIG['self_learning']['strategies']['pattern_matching']:
            opt = self.pattern_based_optimization(recent_trades)
            if opt:
                optimizations.append(opt)
        
        if TRADING_CONFIG['self_learning']['strategies']['reinforcement_learning']:
            opt = self.reinforcement_learning_optimization()
            if opt:
                optimizations.append(opt)
        
        if TRADING_CONFIG['self_learning']['strategies']['ml_optimization']:
            opt = self.ml_based_optimization(recent_trades)
            if opt:
                optimizations.append(opt)
        
        best_optimization = self.select_best_optimization(optimizations)
        
        if best_optimization:
            self.apply_optimization(best_optimization)
            self.optimization_rounds += 1
            
            self.memory.save_memory()
    
    def calculate_performance_metrics(self, trades):
        """Calculate various performance metrics"""
        if not trades:
            return {}
        
        profits = [t['result'].get('profit', 0) for t in trades]
        wins = [p for p in profits if p > 0]
        losses = [p for p in profits if p < 0]
        
        metrics = {
            'total_trades': len(trades),
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'win_rate': len(wins) / max(len(trades), 1),
            'total_profit': sum(profits),
            'avg_win': np.mean(wins) if wins else 0,
            'avg_loss': np.mean(losses) if losses else 0,
            'profit_factor': abs(sum(wins) / max(abs(sum(losses)), 0.01)) if losses else 100,
            'max_drawdown': self.calculate_max_drawdown(profits),
            'sharpe_ratio': self.calculate_sharpe_ratio(profits),
            'expectancy': (len(wins)/len(trades) * np.mean(wins) - 
                          len(losses)/len(trades) * abs(np.mean(losses))) if trades else 0
        }
        
        return metrics
    
    def calculate_max_drawdown(self, returns):
        """Calculate maximum drawdown"""
        cumulative = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / (running_max + 1e-10)
        return abs(np.min(drawdown)) if len(drawdown) > 0 else 0
    
    def calculate_sharpe_ratio(self, returns, risk_free_rate=0.02):
        """Calculate Sharpe ratio"""
        if len(returns) < 2:
            return 0
        
        excess_returns = np.array(returns) - risk_free_rate/252
        if np.std(excess_returns) == 0:
            return 0
        
        return np.mean(excess_returns) / np.std(returns) * np.sqrt(252)
    
    def gradient_ascent_optimization(self, trades):
        """Optimize parameters PER SYMBOL"""
        
        if len(trades) < 50:
            logging.info("❌ Not enough trades for optimization")
            return {}
        
        # Group trades by symbol
        trades_by_symbol = {}
        for trade in trades:
            symbol = trade['trade_data'].get('symbol', 'UNKNOWN')
            if symbol == 'UNKNOWN':
                continue
            
            if symbol not in trades_by_symbol:
                trades_by_symbol[symbol] = []
            trades_by_symbol[symbol].append(trade)
        
        all_optimizations = {}
        
        # Optimize each symbol independently
        for symbol, symbol_trades in trades_by_symbol.items():
            if len(symbol_trades) < 30:
                logging.info(f"⚠️ {symbol}: Only {len(symbol_trades)} trades, need 30+ for optimization")
                continue
            
            logging.info(f"🔧 Optimizing {symbol} with {len(symbol_trades)} trades")
            
            config = get_symbol_config(symbol)
            
            winning_trades = [t for t in symbol_trades if t['result'].get('profit', 0) > 0]
            losing_trades = [t for t in symbol_trades if t['result'].get('profit', 0) < 0]
            
            if len(winning_trades) < 10 or len(losing_trades) < 10:
                logging.info(f"⚠️ {symbol}: Not enough wins/losses for optimization")
                continue
            
            # === OPTIMIZE STRUCTURE SCORES ===
            structure_performance = {}
            
            for trade in symbol_trades:
                structures = trade['market_state'].get('structures', [])
                profit = trade['result'].get('profit', 0)
                
                for struct in structures:
                    if struct not in structure_performance:
                        structure_performance[struct] = {'profits': [], 'count': 0}
                    structure_performance[struct]['profits'].append(profit)
                    structure_performance[struct]['count'] += 1
            
            for struct, perf in structure_performance.items():
                if perf['count'] >= 10:
                    profits = perf['profits']
                    avg_profit = np.mean(profits)
                    std_dev = np.std(profits)
                    
                    if std_dev > 0:
                        t_stat = (avg_profit * np.sqrt(len(profits))) / std_dev
                        
                        if abs(t_stat) > 1.5 and struct in config['structure_scores']:
                            adjustment = np.sign(avg_profit) * min(3, abs(t_stat) * 0.4)
                            old_score = config['structure_scores'][struct]
                            config['structure_scores'][struct] = max(5, min(50, old_score + adjustment))
                            
                            logging.info(f"📊 {symbol} - {struct}: {old_score:.1f} → {config['structure_scores'][struct]:.1f} (t={t_stat:.2f})")
            
            # === OPTIMIZE MTF WEIGHTS ===
            mtf_performance = {}
            for trade in symbol_trades:
                mtf_score = trade['trade_data'].get('mtf_score', 0)
                profit = trade['result'].get('profit', 0)
                
                if 'mtf_details' in trade['trade_data']:
                    mtf_details = trade['trade_data']['mtf_details']
                    for tf in ['m15', 'h1', 'h4']:
                        if tf in mtf_details.get('details', {}):
                            if tf not in mtf_performance:
                                mtf_performance[tf] = {'profits': [], 'count': 0}
                            mtf_performance[tf]['profits'].append(profit * (mtf_details['details'][tf]['score'] / 100))
                            mtf_performance[tf]['count'] += 1
            
            for tf, perf in mtf_performance.items():
                if perf['count'] >= 10 and tf in config['mtf_weights']:
                    profits = perf['profits']
                    avg_profit = np.mean(profits)
                    std_dev = np.std(profits)
                    
                    if std_dev > 0:
                        t_stat = (avg_profit * np.sqrt(len(profits))) / std_dev
                        
                        if abs(t_stat) > 1.0:
                            adjustment = np.sign(avg_profit) * min(5, abs(t_stat) * 0.5)
                            old_weight = config['mtf_weights'][tf]
                            config['mtf_weights'][tf] = max(10, min(70, old_weight + adjustment))
                            
                            logging.info(f"📊 {symbol} - MTF {tf}: {old_weight:.1f} → {config['mtf_weights'][tf]:.1f}")
            
            # Normalize MTF weights to sum to 100
            total_weights = sum(config['mtf_weights'].values())
            if total_weights > 0:
                for tf in config['mtf_weights']:
                    config['mtf_weights'][tf] = (config['mtf_weights'][tf] / total_weights) * 100
            
            # === OPTIMIZE CONTRARIAN RULES ===
            confidence_performance = {}
            for trade in symbol_trades:
                confidence = trade['trade_data'].get('final_confidence', 'MEDIUM')
                trade_type = trade['trade_data'].get('trade_type', 'DIRECTIONAL')
                profit = trade['result'].get('profit', 0)
                
                key = (confidence, trade_type)
                if key not in confidence_performance:
                    confidence_performance[key] = {'profits': [], 'count': 0}
                confidence_performance[key]['profits'].append(profit)
                confidence_performance[key]['count'] += 1
            
            # Find best strategy for each confidence level
            for confidence in ['VERY_HIGH', 'HIGH', 'MEDIUM', 'LOW', 'VERY_LOW']:
                directional_key = (confidence, 'DIRECTIONAL')
                contrarian_key = (confidence, 'CONTRARIAN')
                
                dir_avg = 0
                con_avg = 0
                dir_count = 0
                con_count = 0
                
                if directional_key in confidence_performance and confidence_performance[directional_key]['count'] >= 5:
                    dir_avg = np.mean(confidence_performance[directional_key]['profits'])
                    dir_count = confidence_performance[directional_key]['count']
                
                if contrarian_key in confidence_performance and confidence_performance[contrarian_key]['count'] >= 5:
                    con_avg = np.mean(confidence_performance[contrarian_key]['profits'])
                    con_count = confidence_performance[contrarian_key]['count']
                
                # Switch strategy if one performs significantly better
                if con_count >= 5 and dir_count >= 5:
                    if con_avg > dir_avg * 1.3 and con_avg > 0:
                        if config['contrarian_rules'][confidence] != 'CONTRARIAN':
                            logging.info(f"🔄 {symbol} - {confidence}: Switching to CONTRARIAN (avg profit: {con_avg:.2f} vs {dir_avg:.2f})")
                            config['contrarian_rules'][confidence] = 'CONTRARIAN'
                    elif dir_avg > con_avg * 1.3 and dir_avg > 0:
                        if config['contrarian_rules'][confidence] != 'DIRECTIONAL':
                            logging.info(f"🔄 {symbol} - {confidence}: Switching to DIRECTIONAL (avg profit: {dir_avg:.2f} vs {con_avg:.2f})")
                            config['contrarian_rules'][confidence] = 'DIRECTIONAL'
            
            # === UPDATE STATISTICS ===
            config['trades_count'] = len(symbol_trades)
            config['wins'] = len(winning_trades)
            config['losses'] = len(losing_trades)
            config['win_rate'] = len(winning_trades) / len(symbol_trades)
            config['total_profit'] = sum([t['result'].get('profit', 0) for t in symbol_trades])
            config['last_optimized'] = datetime.now().isoformat()
            
            # === ADJUST RISK MULTIPLIER ===
            if config['win_rate'] > 0.65 and config['trades_count'] > 100:
                # Increase risk if performing well
                config['risk_multiplier'] = min(1.5, config['risk_multiplier'] * 1.05)
                logging.info(f"📈 {symbol}: Increasing risk multiplier to {config['risk_multiplier']:.2f}")
            elif config['win_rate'] < 0.50 and config['trades_count'] > 100:
                # Decrease risk if performing poorly
                config['risk_multiplier'] = max(0.5, config['risk_multiplier'] * 0.95)
                logging.info(f"📉 {symbol}: Decreasing risk multiplier to {config['risk_multiplier']:.2f}")
            
            # === ADJUST ATR MULTIPLIERS BASED ON MFE/MAE ===
            mfe_insights = best_price_tracker.get_optimization_insights()
            symbol_trades_mfe = [t for t in best_price_tracker.completed_trades 
                               if t.get('metadata', {}).get('symbol') == symbol]
            
            if len(symbol_trades_mfe) >= 20:
                winning_symbol_trades = [t for t in symbol_trades_mfe if t['is_winner']]
                losing_symbol_trades = [t for t in symbol_trades_mfe if not t['is_winner']]
                
                if winning_symbol_trades:
                    avg_mfe_efficiency = np.mean([t['mfe_efficiency'] for t in winning_symbol_trades])
                    if avg_mfe_efficiency < 0.6:
                        config['atr_multiplier_tp'] = min(5.0, config['atr_multiplier_tp'] * 1.1)
                        logging.info(f"📊 {symbol}: Increasing TP multiplier to {config['atr_multiplier_tp']:.2f} (MFE efficiency: {avg_mfe_efficiency:.2f})")
                
                if losing_symbol_trades:
                    losers_with_mfe = [t for t in losing_symbol_trades if t['mfe'] > 0]
                    if losers_with_mfe:
                        avg_loser_mfe = np.mean([t['mfe'] for t in losers_with_mfe])
                        avg_loser_mae = np.mean([t['mae'] for t in losing_symbol_trades])
                        
                        if avg_loser_mfe > avg_loser_mae:
                            config['atr_multiplier_sl'] = max(0.5, config['atr_multiplier_sl'] * 0.95)
                            logging.info(f"📊 {symbol}: Tightening SL multiplier to {config['atr_multiplier_sl']:.2f}")
            
            all_optimizations[symbol] = config
        
        return all_optimizations
    
    def genetic_optimization(self, trades):
        """Optimize using genetic algorithm principles"""
        optimizations = {}
        
        param_variations = []
        
        if TRADING_CONFIG['self_learning']['optimizable_params']['mtf_weights']:
            base_weights = TRADING_CONFIG['mtf_scoring']['weights'].copy()
            
            for i in range(3):
                variation = base_weights.copy()
                for tf in variation:
                    adjustment = np.random.uniform(-8, 8)
                    variation[tf] = max(10, min(50, variation[tf] + adjustment))
                
                total = sum(variation.values())
                if total > 0:
                    for tf in variation:
                        variation[tf] = (variation[tf] / total) * 100
                
                param_variations.append({'mtf_weights': variation})
        
        if TRADING_CONFIG['self_learning']['optimizable_params']['confidence_thresholds']:
            base_thresholds = TRADING_CONFIG['mtf_scoring']['confidence_thresholds'].copy()
            
            for i in range(3):
                variation = base_thresholds.copy()
                for level in variation:
                    adjustment = np.random.randint(-4, 4)
                    variation[level] = max(0, min(100, variation[level] + adjustment))
                
                levels = ['VERY_HIGH', 'HIGH', 'MEDIUM', 'LOW']
                for j in range(len(levels)-1):
                    if variation[levels[j]] <= variation[levels[j+1]]:
                        variation[levels[j]] = variation[levels[j+1]] + 1
                
                param_variations.append({'confidence_thresholds': variation})
        
        best_variation = None
        best_score = -float('inf')
        
        for variation in param_variations:
            score = self.evaluate_parameter_set(trades, variation)
            if score > best_score:
                best_score = score
                best_variation = variation
        
        if best_variation:
            optimizations.update(best_variation)
        
        return optimizations
    
    def evaluate_parameter_set(self, trades, parameters):
        """Evaluate how parameters would have performed"""
        score = 0
        
        for trade in trades:
            if self.would_trade_with_parameters(trade, parameters):
                score += 1 if trade['result'].get('profit', 0) > 0 else -1
        
        return score
    
    def would_trade_with_parameters(self, trade, parameters):
        """Check if trade would be taken with given parameters"""
        return True
    
    def pattern_based_optimization(self, trades):
        """Optimize based on pattern recognition"""
        optimizations = {}
        
        conditions = {}
        for trade in trades:
            condition_key = self.get_condition_key(trade['market_state'])
            if condition_key not in conditions:
                conditions[condition_key] = []
            conditions[condition_key].append(trade)
        
        profitable_conditions = []
        for condition, condition_trades in conditions.items():
            if len(condition_trades) >= 5:
                profits = [t['result'].get('profit', 0) for t in condition_trades]
                if np.mean(profits) > 0:
                    profitable_conditions.append(condition)
        
        self.memory.performance_history.append({
            'timestamp': datetime.now().isoformat(),
            'profitable_conditions': profitable_conditions,
            'total_conditions': len(conditions)
        })
        
        return optimizations
    
    def reinforcement_learning_optimization(self):
        """Optimize using reinforcement learning"""
        optimizations = {}
        
        recent_sars = self.memory.state_action_rewards[-50:]
        if len(recent_sars) < 25:
            return optimizations
        
        if TRADING_CONFIG['self_learning']['optimizable_params']['contrarian_rules']:
            action_rewards = {}
            
            for sar in recent_sars:
                state = sar.get('state', {})
                action = sar.get('action', '')
                reward = sar.get('reward', 0)
                
                confidence = state.get('confidence', 'MEDIUM')
                key = (confidence, action)
                
                if key not in action_rewards:
                    action_rewards[key] = {'total': 0, 'count': 0}
                
                action_rewards[key]['total'] += reward
                action_rewards[key]['count'] += 1
            
            current_rules = TRADING_CONFIG['contrarian_trading']['rules'].copy()
            
            for (confidence, action), data in action_rewards.items():
                if data['count'] >= 5:
                    avg_reward = data['total'] / data['count']
                    
                    if avg_reward > 10 and confidence in current_rules:
                        if current_rules[confidence] != action:
                            if np.random.random() < TRADING_CONFIG['self_learning']['learning_rate']:
                                current_rules[confidence] = action
                                logging.info(f"RL: Changing {confidence} to {action} (avg reward: {avg_reward:.1f})")
            
            optimizations['contrarian_rules'] = current_rules
        
        return optimizations
    
    def ml_based_optimization(self, trades):
        """Optimize trailing stops and partial profits using ML"""
        optimizations = {}
        
        if len(trades) < 30:
            return optimizations
        
        trailing_performance = []
        for trade in trades:
            if 'trailing_used' in trade.get('trade_data', {}):
                trailing_performance.append(trade)
        
        if len(trailing_performance) >= 10:
            profits_with_trailing = [t['result'].get('profit', 0) for t in trailing_performance]
            avg_profit = np.mean(profits_with_trailing)
            
            if avg_profit <= 0:
                if TRADING_CONFIG['self_learning']['optimizable_params']['trailing_settings']:
                    current_start = TRADING_CONFIG['trailing_start_r']
                    new_start = max(0.5, min(2.0, current_start + np.random.uniform(-0.2, 0.2)))
                    optimizations['trailing_start_r'] = new_start
                    logging.info(f"ML: Adjusting trailing start from {current_start} to {new_start}")
        
        partial_performance = []
        for trade in trades:
            if 'partial_exits' in trade.get('trade_data', {}):
                partial_performance.append(trade)
        
        if len(partial_performance) >= 10:
            profits_with_partial = [t['result'].get('profit', 0) for t in partial_performance]
            avg_profit_partial = np.mean(profits_with_partial)
            
            if avg_profit_partial > 0:
                if TRADING_CONFIG['self_learning']['optimizable_params']['partial_profit_levels']:
                    current_exits = TRADING_CONFIG['partial_exits'].copy()
                    for i in range(len(current_exits)):
                        current_exits[i]['at_r'] = max(1.0, current_exits[i]['at_r'] + np.random.uniform(-0.1, 0.1))
                        current_exits[i]['close_percent'] = max(0.1, min(0.5, 
                            current_exits[i]['close_percent'] + np.random.uniform(-0.05, 0.05)))
                    
                    optimizations['partial_exits'] = current_exits
        
        return optimizations
    
    def select_best_optimization(self, optimizations_list):
        """Select the best optimization from multiple strategies"""
        if not optimizations_list:
            return None
        
        merged = {}
        for opt in optimizations_list:
            if opt:
                for key, value in opt.items():
                    if key not in merged:
                        merged[key] = value
                    else:
                        if isinstance(value, dict) and isinstance(merged[key], dict):
                            for subkey in value:
                                if subkey in merged[key] and isinstance(value[subkey], (int, float)):
                                    merged[key][subkey] = 0.7 * merged[key][subkey] + 0.3 * value[subkey]
        
        return merged
    
    def apply_optimization(self, optimization):
        """Apply optimizations (now per-symbol)"""
        changes_made = []
        
        # optimization is now a dict of {symbol: config}
        for symbol, config in optimization.items():
            logging.info(f"✅ Applied optimizations for {symbol}")
            changes_made.append(f"{symbol} optimized")
            
            # Config is already updated in gradient_ascent_optimization
            # Just log the changes
            logging.info(f"   Win rate: {config['win_rate']:.1%}")
            logging.info(f"   Trades: {config['trades_count']}")
            logging.info(f"   Risk multiplier: {config['risk_multiplier']:.2f}")
        
        if changes_made:
            self.save_config_snapshot()
        
        return changes_made
    
    def detect_market_regime(self, symbol, lookback=100):
        """Detect current market regime to prevent overfitting"""
        try:
            with mt5_lock:
                rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, lookback)
            
            if rates is None or len(rates) < lookback:
                return 'unknown'
            
            df = pd.DataFrame(rates)
            returns = df['close'].pct_change().dropna()
            
            volatility = returns.std() * np.sqrt(24)
            trend_strength = abs(returns.mean()) / (returns.std() + 1e-10)
            
            if volatility > 0.5:
                regime = 'high_volatility'
            elif volatility < 0.2:
                regime = 'low_volatility'
            elif trend_strength > 1.5:
                regime = 'trending'
            elif trend_strength < 0.5:
                regime = 'ranging'
            else:
                regime = 'normal'
            
            logging.info(f"📈 Market regime: {regime} (vol={volatility:.3f}, trend={trend_strength:.2f})")
            return regime
            
        except Exception as e:
            logging.error(f"Regime detection error: {e}")
            return 'unknown'
    
    def get_condition_key(self, market_state):
        """Create a key representing market condition"""
        trends = market_state.get('trends', {})
        structures = market_state.get('structures', [])
        confidence = market_state.get('confidence', 'MEDIUM')
        
        trend_key = '_'.join([f"{tf}:{trends.get(tf, 'unknown')}" for tf in ['m15', 'h1', 'h4']])
        struct_key = '_'.join(sorted(structures))
        
        return f"{trend_key}|{struct_key}|{confidence}"
    
    def save_config_snapshot(self):
        """Save config snapshot including per-symbol configs"""
        snapshot = {
            'timestamp': datetime.now().isoformat(),
            'global_config': {
                'structure_scores': TRADING_CONFIG['structure_scores'].copy(),
                'mtf_weights': TRADING_CONFIG['mtf_scoring']['weights'].copy(),
                'confidence_thresholds': TRADING_CONFIG['mtf_scoring']['confidence_thresholds'].copy(),
                'contrarian_rules': TRADING_CONFIG['contrarian_trading']['rules'].copy(),
                'risk_by_confidence': TRADING_CONFIG['risk_by_confidence'].copy(),
                'trailing_settings': {
                    'trailing_start_r': TRADING_CONFIG['trailing_start_r'],
                    'trailing_distance_atr': TRADING_CONFIG['trailing_distance_atr']
                },
                'partial_exits': TRADING_CONFIG['partial_exits'].copy()
            },
            'symbol_configs': {symbol: config.copy() for symbol, config in SYMBOL_CONFIGS.items()},
            'symbol_structure_performance': {symbol: perf.copy() for symbol, perf in symbol_structure_performance.items()}
        }
        
        snapshot_path = f"config_snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
        try:
            with open(snapshot_path, 'wb') as f:
                pickle.dump(snapshot, f)
            logging.info(f"💾 Saved snapshot: {snapshot_path}")
        except Exception as e:
            logging.error(f"Error saving config snapshot: {e}")

# Initialize learning system
trading_memory = TradingMemory()
learning_engine = SelfLearningEngine(trading_memory)

# ===== FIXED AUTO-MANAGEMENT SYSTEM =====
class AutoSymbolManager:
    """Fully automatic symbol and structure management - ENHANCED VERSION"""
    
    def __init__(self, trading_config, symbol_configs, trading_memory):
        self.trading_config = trading_config
        self.symbol_configs = symbol_configs
        self.trading_memory = trading_memory
        
        # Configuration thresholds
        self.min_trades_for_decisions = 50
        self.structure_disable_threshold = 15
        self.symbol_remove_threshold = 0.45  # 45% win rate
        self.symbol_reduce_threshold = 0.48  # 48% win rate
        
        # Structure Auto-Management
        self.structure_enable_threshold = 0.55  # 55% win rate
        self.structure_disable_threshold = 0.40  # 40% win rate
        self.min_trades_for_structure_decision = 10
        
        # Performance tracking
        self.last_optimization = datetime.now()
        self.optimization_interval = timedelta(hours=1)
        self.changes_made = []
        
        logging.info("🤖 AutoSymbolManager initialized with SYMBOL-SPECIFIC STRUCTURE OPTIMIZATION")
        
    def apply_learned_parameters(self):
        """CRITICAL FIX: Apply learned parameters from SYMBOL_CONFIGS to TRADING_CONFIG"""
        changes = []
        
        # 1. Update structure scores globally based on symbol performance
        structure_performance = {}
        
        # Collect performance data across all symbols
        for symbol, config in self.symbol_configs.items():
            if config['trades_count'] >= 10:  # Only consider symbols with enough data
                for struct_name, struct_score in config['structure_scores'].items():
                    if struct_name not in structure_performance:
                        structure_performance[struct_name] = {'scores': [], 'count': 0}
                    structure_performance[struct_name]['scores'].append(struct_score)
                    structure_performance[struct_name]['count'] += 1
        
        # Update global structure scores based on average performance across symbols
        for struct_name, perf in structure_performance.items():
            if perf['count'] >= 3:  # At least 3 symbols have data
                avg_score = np.mean(perf['scores'])
                current_score = self.trading_config['structure_scores'].get(struct_name, 25)
                
                # Only update if significantly different
                if abs(avg_score - current_score) > 5:
                    old_score = current_score
                    self.trading_config['structure_scores'][struct_name] = avg_score
                    changes.append(f"Global {struct_name}: {old_score:.1f} → {avg_score:.1f}")
        
        # 2. Update MTF weights based on best performing symbols
        mtf_performance = {'m15': [], 'h1': [], 'h4': []}
        successful_symbols = []
        
        for symbol, config in self.symbol_configs.items():
            if config['trades_count'] >= 20 and config['win_rate'] >= 0.55:
                successful_symbols.append(symbol)
                for tf, weight in config['mtf_weights'].items():
                    mtf_performance[tf].append(weight)
        
        if successful_symbols:
            logging.info(f"📊 Using MTF weights from successful symbols: {successful_symbols}")
            
            for tf in mtf_performance:
                if mtf_performance[tf]:
                    avg_weight = np.mean(mtf_performance[tf])
                    current_weight = self.trading_config['mtf_scoring']['weights'][tf]
                    
                    if abs(avg_weight - current_weight) > 5:
                        old_weight = current_weight
                        self.trading_config['mtf_scoring']['weights'][tf] = avg_weight
                        changes.append(f"MTF {tf}: {old_weight:.1f} → {avg_weight:.1f}")
            
            # Normalize to sum to 100
            total = sum(self.trading_config['mtf_scoring']['weights'].values())
            if total > 0:
                for tf in self.trading_config['mtf_scoring']['weights']:
                    self.trading_config['mtf_scoring']['weights'][tf] = \
                        (self.trading_config['mtf_scoring']['weights'][tf] / total) * 100
        
        # 3. Update confidence thresholds based on actual performance
        if self.trading_memory.trades:
            # Calculate actual win rates by confidence level
            confidence_performance = {}
            for trade in self.trading_memory.trades[-200:]:
                confidence = trade['trade_data'].get('final_confidence', 'MEDIUM')
                profit = trade['result'].get('profit', 0)
                
                if confidence not in confidence_performance:
                    confidence_performance[confidence] = {'wins': 0, 'total': 0}
                
                confidence_performance[confidence]['total'] += 1
                if profit > 0:
                    confidence_performance[confidence]['wins'] += 1
            
            # Adjust thresholds based on actual performance
            current_thresholds = self.trading_config['mtf_scoring']['confidence_thresholds'].copy()
            
            for confidence, perf in confidence_performance.items():
                if perf['total'] >= 10:
                    actual_win_rate = perf['wins'] / perf['total']
                    
                    # Adjust threshold based on performance
                    if confidence == 'VERY_HIGH' and actual_win_rate < 0.7:
                        new_threshold = current_thresholds[confidence] + 5
                        changes.append(f"VERY_HIGH threshold: {current_thresholds[confidence]} → {new_threshold}")
                        current_thresholds[confidence] = new_threshold
                    elif confidence == 'HIGH' and actual_win_rate < 0.65:
                        new_threshold = current_thresholds[confidence] + 3
                        changes.append(f"HIGH threshold: {current_thresholds[confidence]} → {new_threshold}")
                        current_thresholds[confidence] = new_threshold
                    elif confidence == 'MEDIUM' and actual_win_rate < 0.55:
                        new_threshold = current_thresholds[confidence] + 2
                        changes.append(f"MEDIUM threshold: {current_thresholds[confidence]} → {new_threshold}")
                        current_thresholds[confidence] = new_threshold
            
            self.trading_config['mtf_scoring']['confidence_thresholds'] = current_thresholds
        
        # 4. Update risk by confidence based on actual profitability
        if self.trading_memory.trades:
            confidence_profits = {}
            for trade in self.trading_memory.trades[-200:]:
                confidence = trade['trade_data'].get('final_confidence', 'MEDIUM')
                profit = trade['result'].get('profit', 0)
                
                if confidence not in confidence_profits:
                    confidence_profits[confidence] = []
                confidence_profits[confidence].append(profit)
            
            for confidence, profits in confidence_profits.items():
                if len(profits) >= 10:
                    avg_profit = np.mean(profits)
                    
                    # Adjust risk multiplier based on profitability
                    current_risk = self.trading_config['risk_by_confidence'].get(confidence, 1.0)
                    
                    if avg_profit > 0:
                        # Increase risk for profitable confidence levels
                        new_risk = min(1.5, current_risk * 1.1)
                        if new_risk != current_risk:
                            self.trading_config['risk_by_confidence'][confidence] = new_risk
                            changes.append(f"{confidence} risk: {current_risk:.2f} → {new_risk:.2f}")
                    else:
                        # Decrease risk for unprofitable confidence levels
                        new_risk = max(0.5, current_risk * 0.9)
                        if new_risk != current_risk:
                            self.trading_config['risk_by_confidence'][confidence] = new_risk
                            changes.append(f"{confidence} risk: {current_risk:.2f} → {new_risk:.2f}")
        
        if changes:
            logging.info("🔄 Applied learned parameters to global config:")
            for change in changes:
                logging.info(f"   • {change}")
            self.changes_made.extend(changes)
        
        return changes
        
    def should_auto_manage(self):
        """Check if it's time to run auto-management"""
        now = datetime.now()
        return now - self.last_optimization >= self.optimization_interval
    
    def auto_manage(self):
        """Run all automatic management decisions WITH PROTECTION"""
        if not self.should_auto_manage():
            return
        
        self.changes_made = []
        
        # PROTECTION: Never auto-manage symbols with trade history
        symbols_with_history = self.get_symbols_with_trade_history()
        logging.info(f"🛡️ Protecting {len(symbols_with_history)} symbols with trade history")
        
        # 1. CRITICAL: Apply learned parameters FIRST
        self.apply_learned_parameters()
        
        # 2. NEW: Auto-enable/disable structures based on performance
        self.auto_enable_disable_structures()
        
        # Run all auto-management functions WITH PROTECTION
        self.safe_auto_disable_structures(symbols_with_history)
        self.safe_auto_clean_configs(symbols_with_history)
        self.auto_adjust_symbol_trading(symbols_with_history)
        
        self.last_optimization = datetime.now()
        
        if self.changes_made:
            logging.info(f"🤖 AUTO-MANAGEMENT COMPLETE: {len(self.changes_made)} changes applied")
            for change in self.changes_made[:10]:  # Show first 10 changes
                logging.info(f"   • {change}")
            if len(self.changes_made) > 10:
                logging.info(f"   ... and {len(self.changes_made) - 10} more changes")
    
    def auto_enable_disable_structures(self):
        """Auto-enable or disable structures based on performance"""
        if not TRADING_CONFIG['structure_auto_management']['enabled']:
            return
        
        changes = []
        
        for symbol, perf in symbol_structure_performance.items():
            if perf['total_trades'] < 20:  # Need minimum overall trades
                continue
            
            for structure in ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                             'order_block', 'equal_hl', 'fvg']:
                struct_perf = perf[structure]
                
                if struct_perf['trades'] >= self.min_trades_for_structure_decision:
                    win_rate = struct_perf['win_rate']
                    config_key = f'trade_on_{structure}'
                    
                    # Auto-disable poorly performing structures
                    if win_rate < self.structure_disable_threshold:
                        if TRADING_CONFIG.get(config_key, False):
                            TRADING_CONFIG[config_key] = False
                            changes.append(f"Disabled {structure} on {symbol} (WinRate={win_rate:.1%})")
                            logging.info(f"🔧 Auto-disabled {structure} on {symbol} (WinRate={win_rate:.1%})")
                    
                    # Auto-enable well-performing structures
                    elif win_rate > self.structure_enable_threshold:
                        if not TRADING_CONFIG.get(config_key, True):
                            TRADING_CONFIG[config_key] = True
                            changes.append(f"Enabled {structure} on {symbol} (WinRate={win_rate:.1%})")
                            logging.info(f"🔧 Auto-enabled {structure} on {symbol} (WinRate={win_rate:.1%})")
        
        if changes:
            self.changes_made.extend(changes)
            logging.info(f"🔄 Structure auto-management: {len(changes)} changes")
    
    def get_symbols_with_trade_history(self):
        """Get symbols that have trade history - NEVER REMOVE THESE"""
        symbols_with_history = set()
        
        # Check trading memory for recent trades
        for trade in self.trading_memory.trades[-1000:]:
            symbol = trade['trade_data'].get('symbol')
            if symbol:
                symbols_with_history.add(symbol)
        
        # Check MFE/MAE data
        for trade in best_price_tracker.completed_trades:
            symbol = trade.get('metadata', {}).get('symbol')
            if symbol:
                symbols_with_history.add(symbol)
        
        # Check symbol structure performance
        for symbol in symbol_structure_performance.keys():
            symbols_with_history.add(symbol)
        
        logging.info(f"📊 Found {len(symbols_with_history)} symbols with trade history")
        return symbols_with_history
    
    def safe_auto_disable_structures(self, protected_symbols):
        """Disable structures that perform poorly - WITH PROTECTION"""
        changes = []
        
        for symbol, config in self.symbol_configs.items():
            if symbol not in protected_symbols and config['trades_count'] < self.min_trades_for_decisions:
                continue
                
            # Check structure scores
            if 'structure_scores' in config:
                for structure, score in config['structure_scores'].items():
                    config_key = f'trade_on_{structure}'
                    
                    # Disable poorly performing structures
                    if score < self.structure_disable_threshold:
                        if self.trading_config.get(config_key, False):
                            self.trading_config[config_key] = False
                            changes.append(f"Disabled {structure} on {symbol} (score: {score})")
                            logging.info(f"🔧 Auto-disabled {structure} on {symbol} (score: {score})")
                            
                    # Enable well-performing structures (score > 25)
                    elif score > 25:
                        if not self.trading_config.get(config_key, True):
                            self.trading_config[config_key] = True
                            changes.append(f"Enabled {structure} on {symbol} (score: {score})")
                            logging.info(f"🔧 Auto-enabled {structure} on {symbol} (score: {score})")
        
        if changes:
            self.changes_made.extend(changes)
    
    def safe_auto_clean_configs(self, protected_symbols):
        """Remove ONLY truly unused symbol configs - NEVER remove symbols with history"""
        active_symbols = set(self.trading_config['symbol_map'].values())
        symbols_to_remove = []
        
        for symbol in list(self.symbol_configs.keys()):
            # 🛡️ CRITICAL PROTECTION: NEVER remove symbols with trade history
            if symbol in protected_symbols:
                if symbol not in active_symbols:
                    logging.warning(f"🛡️ PROTECTED: {symbol} has trade history but not in symbol_map")
                    # Suggest adding it back
                    if symbol not in active_symbols:
                        logging.warning(f"   💡 Consider adding {symbol} back to symbol_map")
                continue
            
            if symbol not in active_symbols:
                config = self.symbol_configs[symbol]
                
                # Only remove if truly unused (no history, not in map, few trades)
                if config['trades_count'] == 0 and not config.get('last_optimized'):
                    symbols_to_remove.append(symbol)
                    logging.info(f"🗑️ Safe removal: {symbol} (no trades, not optimized)")
                else:
                    logging.warning(f"⚠️ Keeping {symbol}: trades={config['trades_count']}, optimized={config.get('last_optimized')}")
        
        for symbol in symbols_to_remove:
            del self.symbol_configs[symbol]
            logging.info(f"🗑️ Removed unused config for {symbol}")
            self.changes_made.append(f"Removed config for {symbol}")
        
        self.trading_memory.save_memory()
    
    def auto_adjust_symbol_trading(self, protected_symbols):
        """Adjust which symbols to trade based on performance"""
        symbols_to_reduce = []
        symbols_to_consider_removing = []
        
        for symbol, config in self.symbol_configs.items():
            if config['trades_count'] < 100:
                continue
                
            win_rate = config.get('win_rate', 0)
            
            if win_rate < self.symbol_remove_threshold:
                symbols_to_consider_removing.append({
                    'symbol': symbol,
                    'win_rate': win_rate,
                    'trades': config['trades_count']
                })
                
            elif win_rate < self.symbol_reduce_threshold:
                symbols_to_reduce.append({
                    'symbol': symbol,
                    'win_rate': win_rate,
                    'current_risk': config.get('risk_multiplier', 1.0)
                })
        
        # Log recommendations but don't auto-remove protected symbols
        if symbols_to_consider_removing:
            protected_to_remove = [s for s in symbols_to_consider_removing if s['symbol'] in protected_symbols]
            if protected_to_remove:
                logging.warning(f"⚠️ PROTECTED SYMBOLS UNDERPERFORMING (won't auto-remove):")
                for s in protected_to_remove:
                    logging.warning(f"   {s['symbol']}: {s['win_rate']:.1%} win rate, {s['trades']} trades")
            
            non_protected = [s for s in symbols_to_consider_removing if s['symbol'] not in protected_symbols]
            if non_protected:
                logging.warning(f"⚠️ NON-PROTECTED SYMBOLS TO CONSIDER REMOVING: {non_protected}")
                self.changes_made.append(f"Symbols to consider removing: {[s['symbol'] for s in non_protected]}")
            
        if symbols_to_reduce:
            logging.info(f"📉 CONSIDER REDUCING RISK: {symbols_to_reduce}")
            self.changes_made.append(f"Symbols to reduce risk: {[s['symbol'] for s in symbols_to_reduce]}")
            
            # Auto-reduce risk for non-protected symbols
            for symbol_data in symbols_to_reduce:
                symbol = symbol_data['symbol']
                if symbol not in protected_symbols and symbol in self.symbol_configs:
                    config = self.symbol_configs[symbol]
                    config['risk_multiplier'] = max(0.5, config['risk_multiplier'] * 0.8)
                    logging.info(f"📉 Reduced risk for {symbol}: {symbol_data['current_risk']:.2f} → {config['risk_multiplier']:.2f}")
    
    def add_stocks_to_config(self):
        """Add stock symbols back to configuration"""
        stocks_to_add = [
            ('AAPL', 'AAPLm'),
            ('MSFT', 'MSFTm'),
            ('NVDA', 'NVDAm'),
            ('TSLA', 'TSLAm'),
            ('GBPJPY', 'GBPJPYm')
        ]
        
        added = []
        for tv_symbol, mt5_symbol in stocks_to_add:
            if mt5_symbol not in self.symbol_configs:
                get_symbol_config(mt5_symbol)
                added.append(mt5_symbol)
            
            # Add to symbol_map if not present
            if tv_symbol not in self.trading_config['symbol_map']:
                self.trading_config['symbol_map'][tv_symbol] = mt5_symbol
                logging.info(f"➕ Added {tv_symbol} -> {mt5_symbol} to symbol_map")
        
        if added:
            logging.info(f"✅ Added {len(added)} stock symbols: {added}")
            self.trading_memory.save_memory()
        
        return added

# Initialize auto-manager
auto_manager = AutoSymbolManager(TRADING_CONFIG, SYMBOL_CONFIGS, trading_memory)

# Initialize structure threshold optimizer
if STRUCTURE_OPTIMIZER_AVAILABLE:
    structure_threshold_optimizer = StructureThresholdOptimizer(TRADING_CONFIG, trading_memory)
else:
    structure_threshold_optimizer = None

# ===== FIXED ASYNC LEARNING LOOP =====

def update_mfe_mae_tracking(position):
    """Update MFE/MAE tracking for open position"""
    try:
        ticket = position.ticket
        current_price = position.price_current
        entry_price = position.price_open
        
        if ticket not in best_price_tracker.tracked_positions:
            for trade in trade_history:
                if trade.get('ticket') == ticket:
                    metadata = {
                        'structure': trade.get('structure', 'unknown'),
                        'confidence': trade.get('confidence', 'MEDIUM'),
                        'trade_type': trade.get('trade_type', 'DIRECTIONAL')
                    }
                    direction = 'buy' if position.type == mt5.ORDER_TYPE_BUY else 'sell'
                    best_price_tracker.start_tracking(ticket, entry_price, 
                                                      direction, metadata)
                    break
        
        if ticket in best_price_tracker.tracked_positions:
            best_price_tracker.update_tracking(ticket, current_price)
            
    except Exception as e:
        logging.error(f"MFE/MAE tracking error: {e}")

def check_closed_trades():
    """Check for newly closed trades and update structure performance"""
    try:
        # Get all deals from the last 24 hours
        from_date = datetime.now() - timedelta(hours=24)
        
        with mt5_lock:
            deals = mt5.history_deals_get(from_date, datetime.now())
        
        if not deals:
            return
        
        # Group deals by position
        position_deals = {}
        for deal in deals:
            pos_id = deal.position_id
            if pos_id not in position_deals:
                position_deals[pos_id] = []
            position_deals[pos_id].append(deal)
        
        # Find positions that have both entry and exit deals
        for pos_id, deal_list in position_deals.items():
            # Check if we've already processed this position
            already_processed = any(
                trade.get('trade_data', {}).get('ticket') == pos_id 
                for trade in trading_memory.trades[-50:]
            )
            
            if already_processed:
                continue
            
            # Find entry and exit deals
            entry_deal = None
            exit_deal = None
            
            for deal in deal_list:
                if deal.entry == 1:  # Entry
                    entry_deal = deal
                elif deal.entry == 0:  # Exit
                    exit_deal = deal
            
            # If we have both entry and exit, this position is closed
            if entry_deal and exit_deal:
                # Check if this trade is in our pending queue
                trade_in_queue = None
                with learning_lock:
                    for item in pending_learning_queue:
                        if item['result'].get('ticket') == pos_id:
                            trade_in_queue = item
                            break
                
                if trade_in_queue:
                    # Update with actual exit data
                    actual_profit = exit_deal.profit
                    exit_price = exit_deal.price
                    entry_price = entry_deal.price
                    
                    logging.info(f"✅ Trade {pos_id} closed: profit={actual_profit:.2f}")
                    
                    # Clean up position_tracker
                    if pos_id in position_tracker:
                        del position_tracker[pos_id]
                    
                    # Update symbol-structure performance
                    symbol = None
                    structure = None
                    
                    if trade_in_queue:
                        symbol = trade_in_queue.get('decision', {}).get('symbol')
                        structure = trade_in_queue.get('decision', {}).get('structure_name')
                        
                        # Update symbol-structure performance
                        if symbol and structure:
                            update_symbol_structure_performance(symbol, structure, actual_profit)
                            
                            # Log performance update
                            perf = get_symbol_structure_performance(symbol)
                            if structure in perf:
                                struct_perf = perf[structure]
                                logging.info(f"📊 {symbol} - {structure}: Trades={struct_perf['trades']}, WinRate={struct_perf['win_rate']:.1%}, TotalProfit={struct_perf['total_profit']:.2f}")
                    
                    # Finish MFE/MAE tracking
                    if pos_id in best_price_tracker.tracked_positions:
                        mfe_analysis = best_price_tracker.finish_tracking(
                            ticket=pos_id,
                            exit_price=exit_price,
                            profit=actual_profit,
                            exit_reason='closed'
                        )
                        if mfe_analysis:
                            trade_in_queue['mfe_analysis'] = mfe_analysis
                    
                    # Update the trade data
                    trade_in_queue['result']['profit'] = actual_profit
                    trade_in_queue['result']['exit_price'] = exit_price
                    trade_in_queue['result']['entry_price'] = entry_price
                    trade_in_queue['result']['closed_at'] = exit_deal.time
                    
                    # NOW add to trading memory
                    trading_memory.add_trade(
                        trade_data=trade_in_queue['decision'],
                        market_state=trade_in_queue['market_state'],
                        parameters_used={
                            'structure_scores': TRADING_CONFIG['structure_scores'].copy(),
                            'mtf_weights': TRADING_CONFIG['mtf_scoring']['weights'].copy(),
                            'confidence': trade_in_queue['decision'].get('final_confidence', 'MEDIUM'),
                            'risk_amount': TRADING_CONFIG['risk_percent'],
                            'trailing_used': TRADING_CONFIG['use_trailing_stops'],
                            'partial_exits': TRADING_CONFIG['use_partial_profits']
                        },
                        result={
                            'profit': actual_profit,
                            'success': actual_profit > 0,
                            'timestamp': trade_in_queue['result']['timestamp'],
                            'exit_price': exit_price,
                            'entry_price': entry_price,
                            'mfe_analysis': trade_in_queue.get('mfe_analysis')
                        }
                    )
                    
                    # Add to ML training
                    if ML_CONFIG['enabled'] and actual_profit != 0:
                        ml_model.add_training_sample(
                            trade_result={
                                'entry_price': entry_price,
                                'exit_price': exit_price,
                                'profit': actual_profit,
                                'direction': trade_in_queue['result'].get('direction', 'buy'),
                                'atr': trade_in_queue['result'].get('atr', 0),
                                'mfe': trade_in_queue.get('mfe_analysis', {}).get('mfe', 0),
                                'mae': trade_in_queue.get('mfe_analysis', {}).get('mae', 0)
                            },
                            market_state=trade_in_queue['market_state'],
                            decision_data=trade_in_queue['decision']
                        )
                    
                    # Remove from pending queue
                    with learning_lock:
                        if trade_in_queue in pending_learning_queue:
                            pending_learning_queue.remove(trade_in_queue)
                    
                    logging.info(f"📚 Trade {pos_id} added to learning memory")
                    
    except Exception as e:
        logging.error(f"Error checking closed trades: {e}")
        logging.error(traceback.format_exc())

def async_learning_loop():
    """FIXED v6: Complete automation with parameter updates"""
    logging.info("🧠 Learning thread STARTED - v6 with SYMBOL-SPECIFIC STRUCTURE OPTIMIZATION")
    
    # ADD THIS LINE:
    last_threshold_optimization = time.time()

    # First, ensure stocks are in config
    auto_manager.add_stocks_to_config()
    
    while True:
        try:
            last_queue_check = time.time()
            last_trade_check = time.time()
            last_health_check = time.time()
            last_auto_manage = time.time()
            last_learning_run = time.time()
            
            while True:
                try:
                    time.sleep(10)  # Check every 10 seconds
                    
                    if not TRADING_CONFIG['self_learning']['enabled']:
                        continue
                    
                    current_time = time.time()
                    
                    # Health check every 30 seconds
                    if current_time - last_health_check > 30:
                        logging.info(f"🧠 Learning thread healthy - Queue: {len(pending_learning_queue)} items, Memory: {len(trading_memory.trades)} trades")
                        last_health_check = current_time
                    
                    # CHECK FOR CLOSED TRADES every 15 seconds
                    if current_time - last_trade_check > 15:
                        check_closed_trades()
                        last_trade_check = current_time
                    
                    # Run structure threshold optimization every 2 hours
                    if current_time - last_threshold_optimization > 7200:  # 2 hours
                        if len(trading_memory.trades) >= 100 and structure_threshold_optimizer:
                            logging.info("📊 Running automatic threshold optimization...")
                            result = structure_threshold_optimizer.optimize(trading_memory.trades)
                            if result:
                                logging.info(f"✅ Threshold optimization applied: {result}")
                            last_threshold_optimization = current_time

                    # Run learning optimization every 2 hours
                    if current_time - last_learning_run > 7200:  # 2 hours
                        logging.info("🧠 Running learning optimization...")
                        
                        # Check if we have enough trades
                        if len(trading_memory.trades) >= TRADING_CONFIG['self_learning']['min_trades_for_learning']:
                            # Get MFE/MAE insights
                            mfe_insights = best_price_tracker.get_optimization_insights()
                            if mfe_insights:
                                logging.info(f"📊 MFE/MAE insights: {mfe_insights}")
                            
                            # Run optimization
                            learning_engine.optimize_parameters()
                            
                            # CRITICAL: Apply the learned parameters to trading config
                            auto_manager.apply_learned_parameters()
                            
                            logging.info("✅ Learning optimization complete with parameter updates")
                        else:
                            logging.info(f"⚠️ Not enough trades for learning: {len(trading_memory.trades)}/{TRADING_CONFIG['self_learning']['min_trades_for_learning']}")
                        
                        last_learning_run = current_time
                    
                    # Run auto-management every hour
                    if current_time - last_auto_manage > 3600:  # 1 hour
                        logging.info("🤖 Running automatic symbol management...")
                        auto_manager.auto_manage()
                        last_auto_manage = current_time
                    
                except Exception as inner_e:
                    logging.error(f"❌ Processing error in learning loop: {inner_e}")
                    logging.error(f"Traceback: {traceback.format_exc()}")
                    time.sleep(10)
                    
        except Exception as outer_e:
            logging.critical(f"💥 Learning thread CRASHED: {outer_e}")
            logging.critical(f"Traceback: {traceback.format_exc()}")
            
            logging.info("🔄 Restarting learning thread in 30 seconds...")
            time.sleep(30)

def reconcile_closed_positions():
    """Find positions that were opened but never had MFE/MAE finished"""
    try:
        with mt5_lock:
            from_date = datetime.now() - timedelta(days=2)
            deals = mt5.history_deals_get(from_date, datetime.now())
        
        if deals:
            closed_tickets = set()
            for deal in deals:
                if deal.entry == 0:
                    closed_tickets.add(deal.position_id)
            
            for ticket in list(best_price_tracker.tracked_positions.keys()):
                if ticket in closed_tickets:
                    logging.warning(f"Found orphaned tracked position {ticket}, removing...")
                    best_price_tracker.tracked_positions.pop(ticket, None)
                    
    except Exception as e:
        logging.error(f"Reconciliation error: {e}")

# ===== MT5 FUNCTIONS =====



def get_account_info():
    """Get account info with thread safety"""
    try:
        with mt5_lock:
            account = mt5.account_info()
        if not account:
            return None
        return {
            'login': account.login,
            'balance': account.balance,
            'equity': account.equity,
            'profit': account.profit,
            'margin': account.margin,
            'margin_free': account.margin_free,
            'margin_level': account.margin_level if account.margin > 0 else 0
        }
    except Exception as e:
        logging.error(f"Error getting account info: {e}")
        return None

def get_trend_single_tf(symbol, timeframe):
    """Get trend for single timeframe with thread safety"""
    try:
        with mt5_lock:
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 250)
        if rates is None or len(rates) < 200:
            return 'sideways'
        
        df = pd.DataFrame(rates)
        df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
        df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
        
        current = df['close'].iloc[-1]
        ema_50 = df['ema_50'].iloc[-1]
        ema_200 = df['ema_200'].iloc[-1]
        ema_50_prev = df['ema_50'].iloc[-10] if len(df) >= 10 else ema_50
        rising = ema_50 > ema_50_prev
        
        if current > ema_50 > ema_200 and rising:
            return 'uptrend'
        elif current < ema_50 < ema_200 and not rising:
            return 'downtrend'
        return 'sideways'
    except Exception as e:
        logging.error(f"Error getting trend for {symbol} {timeframe}: {e}")
        return 'sideways'

def get_multi_timeframe_trend(symbol):
    """Get multi-timeframe trends"""
    try:
        return {
            'm15': get_trend_single_tf(symbol, TRADING_CONFIG['trend_timeframe']),
            'h1': get_trend_single_tf(symbol, TRADING_CONFIG['htf_trend_timeframe']),
            'h4': get_trend_single_tf(symbol, mt5.TIMEFRAME_H4)
        }
    except Exception as e:
        logging.error(f"Error getting multi-timeframe trend for {symbol}: {e}")
        return {'m15': 'sideways', 'h1': 'sideways', 'h4': 'sideways'}

def score_mtf_alignment(symbol, trade_direction, custom_weights=None):
    """
    Calculates weighted MTF alignment SCORE (0-100) using symbol-specific weights.
    """
    try:
        # Use symbol-specific weights if available
        if custom_weights is None:
            config = get_symbol_config(symbol)
            timeframe_weights = config['mtf_weights']
        else:
            timeframe_weights = custom_weights
            
        sideways_multiplier = TRADING_CONFIG['mtf_scoring']['sideways_multiplier']
        
        trends = get_multi_timeframe_trend(symbol)
        
        score = 0
        score_details = {}
        alignment_count = 0
        
        for tf in ['m15', 'h1', 'h4']:
            trend = trends.get(tf, 'sideways')
            weight = timeframe_weights[tf]
            
            if trade_direction == 'buy':
                if trend == 'uptrend':
                    tf_score = weight
                    alignment_count += 1
                    aligned = True
                elif trend == 'sideways':
                    tf_score = weight * sideways_multiplier
                    aligned = 'neutral'
                else:
                    tf_score = 0
                    aligned = False
            
            elif trade_direction == 'sell':
                if trend == 'downtrend':
                    tf_score = weight
                    alignment_count += 1
                    aligned = True
                elif trend == 'sideways':
                    tf_score = weight * sideways_multiplier
                    aligned = 'neutral'
                else:
                    tf_score = 0
                    aligned = False
            else:
                tf_score = 0
                aligned = False
            
            score_details[tf] = {
                'trend': trend,
                'aligned': aligned,
                'score': tf_score,
                'weight': weight
            }
            score += tf_score
        
        thresholds = TRADING_CONFIG['mtf_scoring']['confidence_thresholds']
        if score >= thresholds['VERY_HIGH']:
            confidence = 'VERY_HIGH'
        elif score >= thresholds['HIGH']:
            confidence = 'HIGH'
        elif score >= thresholds['MEDIUM']:
            confidence = 'MEDIUM'
        elif score >= thresholds['LOW']:
            confidence = 'LOW'
        else:
            confidence = 'VERY_LOW'
        
        stats['mtf_score_distribution'][confidence] += 1
        
        total_possible = sum(timeframe_weights.values())
        alignment_percentage = (score / total_possible) * 100 if total_possible > 0 else 0
        
        breakdown = {
            'total_score': round(score, 2),
            'max_possible': total_possible,
            'alignment_percentage': round(alignment_percentage, 2),
            'timeframes_aligned': alignment_count,
            'confidence': confidence,
            'details': score_details
        }
        
        logging.info(f"MTF SCORE: {symbol} {trade_direction}: {score}/{total_possible} ({alignment_percentage}%) - {confidence}")
        
        return score, breakdown, confidence
        
    except Exception as e:
        logging.error(f"MTF scoring error: {e}")
        return 0, {'error': str(e), 'confidence': 'VERY_LOW'}, 'VERY_LOW'

# ===== PARSING FUNCTIONS =====

def parse_pine_script_alert(data):
    """Parse Pine Script JSON alert from LuxAlgo SMC with robust error handling"""
    try:
        parsed = {
            'symbol': data.get('symbol', TRADING_CONFIG['default_symbol']),
            'timeframe': str(data.get('timeframe', '5')),
            'price': 0.0,
            'structures_detected': [],
            'direction': None,
            'confidence_level': 'LOW',
            'zones': {
                'in_premium': False,
                'in_discount': False,
                'equilibrium': 0.0
            },
            'trend_bias': {
                'internal': 0,
                'swing': 0
            },
            'key_levels': {
                'strong_high': 0.0,
                'strong_low': 0.0
            }
        }
        
        try:
            price_str = data.get('price', '0')
            parsed['price'] = float(price_str)
        except (ValueError, TypeError) as e:
            logging.warning(f"Could not parse price '{data.get('price')}': {e}")
            parsed['price'] = 0.0
        
        zones_data = data.get('zones', {})
        if isinstance(zones_data, dict):
            premium_val = zones_data.get('premium', '0')
            discount_val = zones_data.get('discount', '0')
            
            parsed['zones']['in_premium'] = str(premium_val).strip() in ['1', 'true', 'True', 'TRUE', 'yes', 'Yes', 'YES']
            parsed['zones']['in_discount'] = str(discount_val).strip() in ['1', 'true', 'True', 'TRUE', 'yes', 'Yes', 'YES']
            
            try:
                equilibrium_str = zones_data.get('equilibrium', '0')
                parsed['zones']['equilibrium'] = float(equilibrium_str)
            except (ValueError, TypeError):
                parsed['zones']['equilibrium'] = 0.0
        
        structure_data = data.get('structure', {})
        
        internal_data = structure_data.get('internal', {})
        if isinstance(internal_data, dict):
            def safe_bool(value):
                try:
                    return int(str(value).strip()) == 1
                except:
                    return False
            
            if safe_bool(internal_data.get('bullish_bos', 0)):
                parsed['structures_detected'].append(('internal_bos', 'buy'))
            if safe_bool(internal_data.get('bearish_bos', 0)):
                parsed['structures_detected'].append(('internal_bos', 'sell'))
            if safe_bool(internal_data.get('bullish_choch', 0)):
                parsed['structures_detected'].append(('internal_choch', 'buy'))
            if safe_bool(internal_data.get('bearish_choch', 0)):
                parsed['structures_detected'].append(('internal_choch', 'sell'))
        
        swing_data = structure_data.get('swing', {})
        if isinstance(swing_data, dict):
            def safe_bool(value):
                try:
                    return int(str(value).strip()) == 1
                except:
                    return False
            
            if safe_bool(swing_data.get('bullish_bos', 0)):
                parsed['structures_detected'].append(('swing_bos', 'buy'))
            if safe_bool(swing_data.get('bearish_bos', 0)):
                parsed['structures_detected'].append(('swing_bos', 'sell'))
            if safe_bool(swing_data.get('bullish_choch', 0)):
                parsed['structures_detected'].append(('swing_choch', 'buy'))
            if safe_bool(swing_data.get('bearish_choch', 0)):
                parsed['structures_detected'].append(('swing_choch', 'sell'))
        
        order_blocks_data = data.get('order_blocks', {})
        if isinstance(order_blocks_data, dict):
            def safe_bool(value):
                try:
                    return int(str(value).strip()) == 1
                except:
                    return False
            
            internal_ob = order_blocks_data.get('internal', {})
            if isinstance(internal_ob, dict):
                if safe_bool(internal_ob.get('bullish', 0)):
                    parsed['structures_detected'].append(('order_block', 'buy'))
                if safe_bool(internal_ob.get('bearish', 0)):
                    parsed['structures_detected'].append(('order_block', 'sell'))
            
            swing_ob = order_blocks_data.get('swing', {})
            if isinstance(swing_ob, dict):
                if safe_bool(swing_ob.get('bullish', 0)):
                    parsed['structures_detected'].append(('order_block', 'buy'))
                if safe_bool(swing_ob.get('bearish', 0)):
                    parsed['structures_detected'].append(('order_block', 'sell'))
        
        equal_levels_data = data.get('equal_levels', {})
        if isinstance(equal_levels_data, dict):
            def safe_bool(value):
                try:
                    return int(str(value).strip()) == 1
                except:
                    return False
            
            if safe_bool(equal_levels_data.get('equal_highs', 0)):
                parsed['structures_detected'].append(('equal_hl', 'sell'))
            if safe_bool(equal_levels_data.get('equal_lows', 0)):
                parsed['structures_detected'].append(('equal_hl', 'buy'))
        
        fvg_data = data.get('fair_value_gaps', {})
        if isinstance(fvg_data, dict):
            def safe_bool(value):
                try:
                    return int(str(value).strip()) == 1
                except:
                    return False
            
            if safe_bool(fvg_data.get('bullish', 0)):
                parsed['structures_detected'].append(('fvg', 'buy'))
            if safe_bool(fvg_data.get('bearish', 0)):
                parsed['structures_detected'].append(('fvg', 'sell'))
        
        trend_data = data.get('trend', {})
        if isinstance(trend_data, dict):
            try:
                parsed['trend_bias']['internal'] = int(str(trend_data.get('internal_bias', 0)).strip())
            except:
                parsed['trend_bias']['internal'] = 0
            
            try:
                parsed['trend_bias']['swing'] = int(str(trend_data.get('swing_bias', 0)).strip())
            except:
                parsed['trend_bias']['swing'] = 0
        
        trailing_data = data.get('trailing_levels', {})
        if isinstance(trailing_data, dict):
            try:
                parsed['key_levels']['strong_high'] = float(str(trailing_data.get('strong_high', 0)).strip())
            except:
                parsed['key_levels']['strong_high'] = 0.0
            
            try:
                parsed['key_levels']['strong_low'] = float(str(trailing_data.get('strong_low', 0)).strip())
            except:
                parsed['key_levels']['strong_low'] = 0.0
        
        return parsed
        
    except Exception as e:
        logging.error(f"Error parsing alert data: {e}")
        return {
            'symbol': TRADING_CONFIG['default_symbol'],
            'timeframe': '5',
            'price': 0.0,
            'structures_detected': [],
            'direction': None,
            'confidence_level': 'LOW',
            'zones': {
                'in_premium': False,
                'in_discount': False,
                'equilibrium': 0.0
            },
            'trend_bias': {
                'internal': 0,
                'swing': 0
            },
            'key_levels': {
                'strong_high': 0.0,
                'strong_low': 0.0
            }
        }

# ===== ENHANCED SMC STRUCTURE EVALUATION =====

def evaluate_smc_structures(parsed_data, symbol=None):
    """Evaluate SMC structures using symbol-specific BEST structures - FIXED VERSION"""
    # Get symbol-specific config
    if symbol:
        config = get_symbol_config(symbol)
        structure_scores = config['structure_scores'].copy()  # Make a copy
        
        # Get symbol's best structures
        perf = get_symbol_structure_performance(symbol)
        best_structures = perf.get('best_structures', [])
        worst_structures = perf.get('worst_structures', [])
        
        # Create dynamic scoring based on performance
        dynamic_structure_scores = structure_scores.copy()
        
        # Get multipliers
        boost_multiplier = TRADING_CONFIG['structure_auto_management'].get('boost_multiplier', 1.5)
        reduce_multiplier = TRADING_CONFIG['structure_auto_management'].get('reduce_multiplier', 0.5)
        
        # CRITICAL FIX: Process each structure only ONCE
        # Priority: BEST takes precedence over WORST
        for struct in structure_scores.keys():
            if struct in best_structures:
                # Structure is BEST - boost it
                old_score = dynamic_structure_scores[struct]
                dynamic_structure_scores[struct] = min(50, old_score * boost_multiplier)
                logging.info(f"🎯 {symbol}: Boosting {struct} score to {dynamic_structure_scores[struct]:.1f}")
            elif struct in worst_structures:
                # Structure is WORST (and NOT in best) - reduce it
                old_score = dynamic_structure_scores[struct]
                dynamic_structure_scores[struct] = max(5, old_score * reduce_multiplier)
                logging.info(f"⚠️ {symbol}: Reducing {struct} score to {dynamic_structure_scores[struct]:.1f}")
            # else: structure is neutral - keep original score
    else:
        structure_scores = TRADING_CONFIG['structure_scores']
        dynamic_structure_scores = structure_scores.copy()
    
    structures = parsed_data.get('structures_detected', [])
    if not structures:
        return False, None, 'VERY_LOW', 0, "No structures detected"
    
    buy_score = 0
    sell_score = 0
    best_buy_structure = None
    best_sell_structure = None
    
    for struct_type, direction in structures:
        config_key = f'trade_on_{struct_type}'
        if not TRADING_CONFIG.get(config_key, False):
            continue
        
        # USE DYNAMIC SYMBOL-SPECIFIC SCORES
        base_score = dynamic_structure_scores.get(struct_type, 10)
        
        history = structure_history.get(struct_type, {'wins': 0, 'trades': 0})
        win_rate = history['wins'] / max(1, history['trades'])
        score = base_score * (0.8 + 0.4 * win_rate)
        
        if direction == 'buy':
            buy_score += score
            if not best_buy_structure or score > dynamic_structure_scores.get(best_buy_structure, 0):
                best_buy_structure = struct_type
        else:
            sell_score += score
            if not best_sell_structure or score > dynamic_structure_scores.get(best_sell_structure, 0):
                best_sell_structure = struct_type
    
    if buy_score > sell_score:
        signal = 'buy'
        strength = buy_score
        best_structure = best_buy_structure
    elif sell_score > buy_score:
        signal = 'sell'
        strength = sell_score
        best_structure = best_sell_structure
    else:
        signal = None
        strength = 0
        best_structure = None
    
    if strength > 35:
        confidence = 'VERY_HIGH'
    elif strength > 25:
        confidence = 'HIGH'
    elif strength > 15:
        confidence = 'MEDIUM'
    elif strength > 8:
        confidence = 'LOW'
    else:
        confidence = 'VERY_LOW'
    
    return True, signal, confidence, strength, best_structure

# ===== ZONE SCORING =====

def score_zone_quality(parsed_alert_data, trade_direction):
    """
    Scores the zone signal quality based on SMC principles.
    """
    try:
        zones = parsed_alert_data.get('zones', {})
        structure_list = parsed_alert_data.get('structures_detected', [])
        
        score = 50
        reasons = []
        
        config = TRADING_CONFIG['zone_scoring']
        
        in_premium = bool(zones.get('in_premium', False))
        in_discount = bool(zones.get('in_discount', False))
        
        if trade_direction == 'buy':
            if in_discount:
                score += config['ideal_zone_bonus']
                reasons.append("BUY in discount zone (ideal)")
            elif not in_premium and not in_discount:
                score += config['good_zone_bonus']
                reasons.append("BUY in equilibrium zone (good)")
            else:
                score += config['caution_zone_penalty']
                reasons.append("BUY in premium zone (caution)")
        
        elif trade_direction == 'sell':
            if in_premium:
                score += config['ideal_zone_bonus']
                reasons.append("SELL in premium zone (ideal)")
            elif not in_premium and not in_discount:
                score += config['good_zone_bonus']
                reasons.append("SELL in equilibrium zone (good)")
            else:
                score += config['caution_zone_penalty']
                reasons.append("SELL in discount zone (caution)")
        
        confirming_structures = []
        for struct_type, struct_dir in structure_list:
            if struct_dir == trade_direction:
                confirming_structures.append(struct_type)
        
        if len(confirming_structures) >= 2:
            score += config['multiple_structure_bonus']
            reasons.append(f"Multiple confirming structures: {confirming_structures}")
        
        if not in_premium and not in_discount:
            alert_price = parsed_alert_data.get('price', 0)
            equilibrium = zones.get('equilibrium', alert_price)
            
            if equilibrium > 0:
                price_diff_pct = abs(alert_price - equilibrium) / equilibrium
                
                if price_diff_pct < config['proximity_threshold_close']:
                    score += config['equilibrium_proximity_bonus_close']
                    reasons.append("Close to equilibrium (excellent entry)")
                elif price_diff_pct < config['proximity_threshold_near']:
                    score += config['equilibrium_proximity_bonus_near']
                    reasons.append("Near equilibrium (good entry)")
        
        contradictory_structures = []
        for struct_type, struct_dir in structure_list:
            if struct_dir != trade_direction:
                contradictory_structures.append(struct_type)
        
        if contradictory_structures:
            score += config['contradictory_structure_penalty']
            reasons.append(f"Contradictory structures present: {contradictory_structures}")
        
        score = max(0, min(100, score))
        
        if score >= 80:
            zone_confidence = 'VERY_HIGH'
        elif score >= 70:
            zone_confidence = 'HIGH'
        elif score >= 55:
            zone_confidence = 'MEDIUM'
        elif score >= 40:
            zone_confidence = 'LOW'
        else:
            zone_confidence = 'VERY_LOW'
        
        stats['zone_score_distribution'][zone_confidence] += 1
        
        min_mult, max_mult = TRADING_CONFIG.get('zone_sizing_range', [0.8, 1.2])
        priority_multiplier = min_mult + (score / 100) * (max_mult - min_mult)
        
        explanation = " | ".join(reasons)
        
        return score, explanation, priority_multiplier, zone_confidence
    
    except Exception as e:
        logging.error(f"Zone scoring error: {e}")
        return 50, f"Scoring error: {str(e)}", 1.0, 'MEDIUM'

def validate_zone_data(parsed_alert_data):
    """Validates zone data from Pine Script alert with robust error handling"""
    try:
        zones = parsed_alert_data.get('zones', {})
        
        if not isinstance(zones, dict):
            return False, "Zone data is not a valid dictionary"
        
        required_keys = ['in_premium', 'in_discount', 'equilibrium']
        for key in required_keys:
            if key not in zones:
                logging.warning(f"Missing zone key: {key} in zones: {zones}")
                return False, f"Missing required zone key: {key}"
        
        try:
            in_premium = bool(zones['in_premium'])
        except:
            in_premium = False
            
        try:
            in_discount = bool(zones['in_discount'])
        except:
            in_discount = False
        
        if in_premium and in_discount:
            logging.warning(f"Price reported in both premium and discount zones")
        
        equilibrium_raw = zones.get('equilibrium', 0)
        
        try:
            if isinstance(equilibrium_raw, str):
                equilibrium = float(equilibrium_raw.strip())
            else:
                equilibrium = float(equilibrium_raw)
        except (ValueError, TypeError) as e:
            logging.warning(f"Cannot convert equilibrium '{equilibrium_raw}' to float: {e}")
            return False, f"Cannot convert equilibrium to number: {equilibrium_raw}"
        
        if equilibrium <= -1000:
            return False, f"Unrealistic equilibrium price: {equilibrium}"
        
        alert_price = parsed_alert_data.get('price', 0)
        
        if not in_premium and not in_discount:
            if equilibrium == 0:
                return False, "Equilibrium zone but equilibrium price is 0"
            
            if equilibrium > 0:
                price_diff_pct = abs(alert_price - equilibrium) / equilibrium
                
                if price_diff_pct > 0.10:  
                    logging.warning(f"Price-equilibrium discrepancy: Alert={alert_price}, Equil={equilibrium}, Diff={price_diff_pct:.2%}")
        
        if equilibrium == 0:
            logging.warning(f"Equilibrium price is 0, but allowing trade. Zones: premium={in_premium}, discount={in_discount}")
        
        return True, "Zone data validation passed"
    
    except Exception as e:
        logging.error(f"Zone validation error: {str(e)}")
        return True, f"Validation error (proceeding anyway): {str(e)}"

# ===== POSITION SIZING AND ATR =====

def adjust_position_size_by_mtf(base_lot_size, mtf_score):
    """Adjusts position size based on MTF alignment score"""
    if not TRADING_CONFIG.get('use_mtf_sizing', False):
        return base_lot_size
    
    min_mult, max_mult = TRADING_CONFIG.get('mtf_sizing_range', [0.7, 1.3])
    
    multiplier = min_mult + (mtf_score / 100) * (max_mult - min_mult)
    adjusted_lot = base_lot_size * multiplier
    
    logging.info(f"MTF Position Adjustment: Score={mtf_score} → Multiplier={multiplier:.2f}")
    logging.info(f"  Base lot: {base_lot_size} → Adjusted: {adjusted_lot}")
    
    return adjusted_lot

def get_atr(symbol, period=14, timeframe=mt5.TIMEFRAME_M15):
    """Get ATR with thread safety"""
    try:
        with mt5_lock:
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, period + 1)
        if rates is None or len(rates) < period:
            return None
        
        df = pd.DataFrame(rates)
        
        tr_list = []
        for i in range(1, len(df)):
            high_low = df['high'].iloc[i] - df['low'].iloc[i]
            high_close = abs(df['high'].iloc[i] - df['close'].iloc[i-1])
            low_close = abs(df['low'].iloc[i] - df['close'].iloc[i-1])
            tr = max(high_low, high_close, low_close)
            tr_list.append(tr)
        
        atr = sum(tr_list) / len(tr_list) if tr_list else None
        return atr
        
    except Exception as e:
        logging.error(f"Error getting ATR for {symbol}: {e}")
        return None

def calculate_lot_size(symbol, base_risk_percent, sl_points, confidence, score=50):
    """Calculate lot size dynamically with error handling"""
    try:
        with mt5_lock:
            account = mt5.account_info()
            symbol_info = mt5.symbol_info(symbol)
        
        if not account or not symbol_info or sl_points <= 0:
            logging.warning(f"Lot calculation failed")
            return symbol_info.volume_min if symbol_info else 0.01
        
        balance = account.balance
        
        conf_risk_map = TRADING_CONFIG['risk_by_confidence']
        confidence_mult = conf_risk_map.get(confidence, 1.0)
        
        score_mult = max(0.5, min(1.3, score / 50))
        
        effective_risk_percent = base_risk_percent * confidence_mult * score_mult
        risk_amount = balance * (effective_risk_percent / 100)
        
        pip_value = symbol_info.trade_tick_value / symbol_info.trade_tick_size
        lot = risk_amount / (sl_points * pip_value)
        
        lot = max(symbol_info.volume_min, min(symbol_info.volume_max, lot))
        lot = round(lot / symbol_info.volume_step) * symbol_info.volume_step
        
        logging.info(f"Lot calculation: balance={balance:.2f}, risk_percent={effective_risk_percent:.2f}%, risk_amount={risk_amount:.2f}, lot={lot}")
        
        return lot
    except Exception as e:
        logging.error(f"Lot calculation error: {e}")
        return 0.01

# ===== TRADE TYPE DETERMINATION =====

def determine_trade_type(confidence, signal_direction, symbol=None):
    """
    Determine trade type based on confidence and signal direction.
    Returns: (trade_type, execution_direction)
    """
    # Use symbol-specific rules if available
    if symbol:
        config = get_symbol_config(symbol)
        contrarian_rules = config['contrarian_rules']
    else:
        contrarian_rules = TRADING_CONFIG['contrarian_trading']['rules']
    
    if confidence not in contrarian_rules:
        return 'NEUTRAL', None
    
    trade_strategy = contrarian_rules[confidence]
    
    if trade_strategy == 'DIRECTIONAL':
        return 'DIRECTIONAL', signal_direction
    elif trade_strategy == 'CONTRARIAN':
        if signal_direction == 'buy':
            return 'CONTRARIAN', 'sell'
        elif signal_direction == 'sell':
            return 'CONTRARIAN', 'buy'
        else:
            return 'NEUTRAL', None
    else:
        return 'NEUTRAL', None

# ===== TRADE PROCESSING =====

def process_alert_for_trading(data):
    """
    Main alert processing logic with CONTRARIAN trading + REGIME DETECTION
    Now includes market regime awareness for adaptive strategy
    """
    decision = {
        'should_trade': False,
        'reason': '',
        'signal_direction': None,
        'execution_direction': None,
        'trade_type': 'NEUTRAL',
        'symbol': '',
        'final_confidence': 'VERY_LOW',
        'total_score': 0,
        'structure_score': 0,
        'mtf_score': 0,
        'zone_score': 0,
        'mtf_details': {},
        'zone_details': {},
        'position_sizing_multiplier': 1.0,
        'parsed_data': None,
        # NEW: Regime detection fields
        'market_regime': 'unknown',
        'regime_params': {},
        'regime_data': {},
        'regime_adjustments_applied': False
    }
    
    try:
        # === PARSE ALERT DATA ===
        parsed = parse_pine_script_alert(data)
        decision['parsed_data'] = parsed
        tv_symbol = parsed['symbol']
        symbol = TRADING_CONFIG['symbol_map'].get(tv_symbol, tv_symbol)
        if not symbol.endswith('m'):
            symbol += 'm'
        decision['symbol'] = symbol
        
        logging.info(f"=" * 80)
        logging.info(f"🔔 ALERT RECEIVED: {symbol}")
        logging.info(f"=" * 80)
        
        # ============================================================
        # === NEW: MARKET REGIME DETECTION ===
        # ============================================================
        logging.info(f"🔍 Step 1: Detecting market regime for {symbol}...")
        
        # Try to get cached regime first (avoid recalculating every alert)
        cached_regime = regime_detector.get_cached_regime(symbol)
        
        if cached_regime:
            regime_name = cached_regime['regime']
            regime_params = regime_detector.regimes.get(regime_name, {})
            regime_data = cached_regime
            
            # Check cache age
            cached_time = datetime.fromisoformat(cached_regime['timestamp'])
            age_minutes = (datetime.now() - cached_time).total_seconds() / 60
            
            logging.info(f"📋 Using cached regime: {regime_name.upper()}")
            logging.info(f"   Cache age: {age_minutes:.1f} minutes")
        else:
            # Detect fresh
            logging.info(f"🔄 Running fresh regime detection...")
            regime_name, regime_params, regime_data = regime_detector.detect_regime(symbol)
        
        # Store in decision
        decision['market_regime'] = regime_name
        decision['regime_params'] = regime_params
        decision['regime_data'] = regime_data
        
        # Log regime with details
        if regime_name != 'unknown':
            regime_desc = regime_params.get('description', 'No description')
            confidence = regime_data.get('confidence', 0)
            
            logging.info(f"")
            logging.info(f"🎯 REGIME DETECTED: {regime_name.upper()}")
            logging.info(f"   Description: {regime_desc}")
            logging.info(f"   Confidence: {confidence:.0%}")
            logging.info(f"   Volatility: {regime_data.get('volatility', 0):.4f}")
            logging.info(f"   Trend Strength: {regime_data.get('trend_strength', 0):.4f}")
            logging.info(f"   Adjustments:")
            logging.info(f"     • SL Multiplier: {regime_params.get('atr_mult_sl', 1.0):.2f}x")
            logging.info(f"     • TP Multiplier: {regime_params.get('atr_mult_tp', 1.0):.2f}x")
            logging.info(f"     • Confidence: {regime_params.get('confidence_adj', 1.0):.2f}x")
            logging.info(f"     • Risk: {regime_params.get('risk_adj', 1.0):.2f}x")
            logging.info(f"")
        else:
            logging.warning(f"⚠️ Could not determine regime for {symbol}")
        
        # === VALIDATE ZONE DATA ===
        logging.info(f"🔍 Step 2: Validating zone data...")
        is_valid, error_msg = validate_zone_data(parsed)
        if not is_valid:
            stats['zone_filter_rejects'] += 1
            decision['reason'] = f"Zone validation failed: {error_msg}"
            logging.warning(f"❌ {decision['reason']}")
            return decision
        
        logging.info(f"✅ Zone data valid")
        
        # === EVALUATE SMC STRUCTURES ===
        logging.info(f"🔍 Step 3: Evaluating SMC structures...")
        should_trade, signal_direction, struct_conf, struct_score, struct_reason = evaluate_smc_structures(parsed, symbol=symbol)
        
        if not should_trade:
            stats['structure_filter_rejects'] += 1
            decision['reason'] = f"STRUCTURE: {struct_reason}"
            logging.warning(f"❌ {decision['reason']}")
            return decision
        
        decision['signal_direction'] = signal_direction
        decision.update({
            'structure_score': struct_score,
            'structure_name': struct_reason
        })
        
        logging.info(f"✅ Structure valid: {struct_reason} ({signal_direction.upper()})")
        logging.info(f"   Structure score: {struct_score:.1f}")
        
        # === MTF SCORING ===
        logging.info(f"🔍 Step 4: Calculating MTF alignment...")
        if TRADING_CONFIG['mtf_scoring']['enabled']:
            mtf_score, mtf_details, mtf_confidence = score_mtf_alignment(symbol, signal_direction)
            decision['mtf_score'] = mtf_score
            decision['mtf_details'] = mtf_details
            decision['mtf_confidence'] = mtf_confidence
            
            logging.info(f"✅ MTF Score: {mtf_score:.1f}/100 ({mtf_confidence})")
            
            min_mtf_score = TRADING_CONFIG['mtf_scoring']['min_score_threshold']
            if mtf_score < min_mtf_score:
                stats['trend_filter_rejects'] += 1
                decision['reason'] = f"MTF score too low: {mtf_score:.1f} (min: {min_mtf_score})"
                logging.warning(f"❌ {decision['reason']}")
                return decision
        else:
            mtf_score = 50
            decision['mtf_score'] = mtf_score
            decision['mtf_confidence'] = 'MEDIUM'
        
        # === ZONE SCORING ===
        logging.info(f"🔍 Step 5: Calculating zone quality...")
        if TRADING_CONFIG['zone_scoring']['enabled']:
            zone_score, zone_reason, zone_multiplier, zone_confidence = score_zone_quality(parsed, signal_direction)
            decision['zone_score'] = zone_score
            decision['zone_details'] = {
                'reason': zone_reason,
                'confidence': zone_confidence,
                'multiplier': zone_multiplier
            }
            
            logging.info(f"✅ Zone Score: {zone_score:.1f}/100 ({zone_confidence})")
            logging.info(f"   {zone_reason}")
            
            if zone_confidence == 'VERY_LOW':
                stats['zone_filter_rejects'] += 1
                decision['reason'] = f"Zone confidence too low: {zone_confidence}"
                logging.warning(f"❌ {decision['reason']}")
                return decision
        else:
            zone_score = 50
            decision['zone_score'] = zone_score
        
        # ============================================================
        # === CALCULATE TOTAL SCORE (BASE) ===
        # ============================================================
        logging.info(f"")
        logging.info(f"📊 Step 6: Calculating total score...")
        
        base_total_score = (
            struct_score * 0.4 +
            mtf_score * 0.35 +
            zone_score * 0.25
        )
        
        logging.info(f"   Structure: {struct_score:.1f} × 0.40 = {struct_score * 0.4:.1f}")
        logging.info(f"   MTF:       {mtf_score:.1f} × 0.35 = {mtf_score * 0.35:.1f}")
        logging.info(f"   Zone:      {zone_score:.1f} × 0.25 = {zone_score * 0.25:.1f}")
        logging.info(f"   ─────────────────────────────")
        logging.info(f"   BASE SCORE: {base_total_score:.1f}")
        
        # ============================================================
        # === APPLY REGIME ADJUSTMENTS TO SCORE ===
        # ============================================================
        if 'confidence_adj' in decision['regime_params']:
            confidence_multiplier = decision['regime_params']['confidence_adj']
            old_score = base_total_score
            total_score = base_total_score * confidence_multiplier
            
            logging.info(f"")
            logging.info(f"🎯 Applying regime adjustment ({regime_name}):")
            logging.info(f"   Base score:        {old_score:.1f}")
            logging.info(f"   Regime multiplier: {confidence_multiplier:.2f}x")
            logging.info(f"   ─────────────────────────────")
            logging.info(f"   ADJUSTED SCORE:    {total_score:.1f}")
            
            decision['regime_adjustments_applied'] = True
            
            # Log why adjustment was made
            if confidence_multiplier < 1.0:
                logging.info(f"   ⚠️ Score REDUCED due to {regime_name} conditions")
            elif confidence_multiplier > 1.0:
                logging.info(f"   ✅ Score BOOSTED due to favorable {regime_name} conditions")
        else:
            total_score = base_total_score
            logging.info(f"   No regime adjustment (using base score)")
        
        decision['total_score'] = total_score
        
        # ============================================================
        # === DETERMINE FINAL CONFIDENCE ===
        # ============================================================
        logging.info(f"")
        logging.info(f"🎯 Step 7: Determining confidence level...")
        
        if total_score >= 80:
            final_confidence = 'VERY_HIGH'
        elif total_score >= 70:
            final_confidence = 'HIGH'
        elif total_score >= 55:
            final_confidence = 'MEDIUM'
        elif total_score >= 40:
            final_confidence = 'LOW'
        else:
            final_confidence = 'VERY_LOW'
        
        decision['final_confidence'] = final_confidence
        
        # Log confidence determination
        thresholds = TRADING_CONFIG['mtf_scoring']['confidence_thresholds']
        logging.info(f"   Score: {total_score:.1f}")
        logging.info(f"   Thresholds:")
        logging.info(f"     • VERY_HIGH: ≥{thresholds['VERY_HIGH']}")
        logging.info(f"     • HIGH:      ≥{thresholds['HIGH']}")
        logging.info(f"     • MEDIUM:    ≥{thresholds['MEDIUM']}")
        logging.info(f"     • LOW:       ≥{thresholds['LOW']}")
        logging.info(f"   ─────────────────────────────")
        logging.info(f"   CONFIDENCE: {final_confidence}")
        
        if decision['regime_adjustments_applied']:
            logging.info(f"   (after regime adjustment from {regime_name})")
        
        # === DETERMINE TRADE TYPE (DIRECTIONAL vs CONTRARIAN) ===
        logging.info(f"")
        logging.info(f"🎯 Step 8: Determining trade type...")
        
        trade_type, execution_direction = determine_trade_type(final_confidence, signal_direction, symbol=symbol)
        decision['trade_type'] = trade_type
        decision['execution_direction'] = execution_direction
        
        logging.info(f"   Signal direction:    {signal_direction.upper()}")
        logging.info(f"   Confidence:          {final_confidence}")
        logging.info(f"   Trade type:          {trade_type}")
        logging.info(f"   Execution direction: {execution_direction.upper() if execution_direction else 'NONE'}")
        
        # === CHECK IF TRADE TYPE IS ALLOWED ===
        if trade_type == 'DIRECTIONAL' and not TRADING_CONFIG.get('allow_directional_trades', True):
            decision['reason'] = f"Directional trades are disabled"
            logging.warning(f"❌ {decision['reason']}")
            return decision
        
        elif trade_type == 'CONTRARIAN' and not TRADING_CONFIG.get('allow_contrarian_trades', True):
            decision['reason'] = f"Contrarian trades are disabled"
            logging.warning(f"❌ {decision['reason']}")
            return decision
        
        elif trade_type == 'NEUTRAL' and not TRADING_CONFIG.get('allow_medium_confidence_trades', True):
            decision['reason'] = f"Medium confidence trades are disabled"
            logging.warning(f"❌ {decision['reason']}")
            return decision
        
        # === CHECK IF NEUTRAL (NO TRADE) ===
        if trade_type == 'NEUTRAL':
            decision['reason'] = f"No trade for {final_confidence} confidence (NEUTRAL strategy)"
            logging.info(f"ℹ️ {decision['reason']}")
            return decision
        
        # ============================================================
        # === CALCULATE POSITION SIZING ===
        # ============================================================
        logging.info(f"")
        logging.info(f"💰 Step 9: Calculating position sizing...")
        
        # Apply symbol-specific risk multiplier
        symbol_config = get_symbol_config(symbol)
        risk_multiplier = symbol_config['risk_multiplier']
        
        logging.info(f"   Symbol risk multiplier: {risk_multiplier:.2f}x")
        
        # Apply contrarian multiplier if applicable
        if trade_type == 'CONTRARIAN':
            contrarian_mult = TRADING_CONFIG['contrarian_trading'].get('contrarian_multiplier', 1.0)
            risk_multiplier *= contrarian_mult
            logging.info(f"   Contrarian multiplier:  {contrarian_mult:.2f}x")
        
        # Apply regime risk adjustment
        if 'risk_adj' in decision['regime_params']:
            regime_risk_adj = decision['regime_params']['risk_adj']
            risk_multiplier *= regime_risk_adj
            logging.info(f"   Regime risk adjustment: {regime_risk_adj:.2f}x ({regime_name})")
        
        base_multiplier = risk_multiplier
        
        # Apply MTF sizing
        if TRADING_CONFIG['use_mtf_sizing']:
            mtf_mult = adjust_position_size_by_mtf(1.0, mtf_score)
            base_multiplier *= mtf_mult
            logging.info(f"   MTF sizing:             {mtf_mult:.2f}x")
        
        # Apply zone sizing
        if TRADING_CONFIG['use_zone_sizing']:
            zone_mult = zone_multiplier
            base_multiplier *= zone_mult
            logging.info(f"   Zone sizing:            {zone_mult:.2f}x")
        
        # Apply confidence sizing
        if TRADING_CONFIG['use_confidence_sizing']:
            confidence_mult = TRADING_CONFIG['risk_by_confidence'].get(final_confidence, 1.0)
            base_multiplier *= confidence_mult
            logging.info(f"   Confidence sizing:      {confidence_mult:.2f}x")
        
        decision['position_sizing_multiplier'] = base_multiplier
        
        logging.info(f"   ─────────────────────────────")
        logging.info(f"   FINAL MULTIPLIER: {base_multiplier:.2f}x")
        
        # === TRADE APPROVED ===
        decision['should_trade'] = True
        
        # Create detailed reason
        reason_parts = []
        reason_parts.append(f"{trade_type}")
        reason_parts.append(f"Signal={signal_direction}")
        reason_parts.append(f"Execute={execution_direction}")
        reason_parts.append(f"Confidence: {final_confidence}")
        reason_parts.append(f"Score: {total_score:.1f}")
        reason_parts.append(f"Regime: {regime_name}")
        
        decision['reason'] = " | ".join(reason_parts)
        
        # === FINAL SUMMARY ===
        logging.info(f"")
        logging.info(f"{'=' * 80}")
        logging.info(f"✅ TRADE APPROVED")
        logging.info(f"{'=' * 80}")
        logging.info(f"Type:       {trade_type}")
        logging.info(f"Signal:     {signal_direction.upper()}")
        logging.info(f"Execute:    {execution_direction.upper()}")
        logging.info(f"Confidence: {final_confidence}")
        logging.info(f"Score:      {total_score:.1f} (regime-adjusted from {base_total_score:.1f})")
        logging.info(f"Regime:     {regime_name.upper()}")
        logging.info(f"Structure:  {struct_reason}")
        logging.info(f"Position:   {base_multiplier:.2f}x base risk")
        logging.info(f"{'=' * 80}")
        
        return decision
        
    except Exception as e:
        logging.error(f"❌ Error in process_alert_for_trading: {e}")
        logging.error(traceback.format_exc())
        decision['reason'] = f"Processing error: {str(e)}"
        return decision

# ===== EXECUTE TRADE WITH ML, TRAILING STOPS & PARTIAL PROFITS =====

def execute_trade_from_alert(data, decision):
    """
    Execute trade with ML-based SL/TP, trailing stops, partial profits, and REGIME ADJUSTMENTS
    Now includes regime-aware stop loss and take profit placement
    """
    try:
        symbol = decision['symbol']
        parsed = decision.get('parsed_data')
        
        logging.info(f"")
        logging.info(f"{'=' * 80}")
        logging.info(f"🚀 EXECUTING TRADE: {symbol}")
        logging.info(f"{'=' * 80}")
        
        # === GET MARKET PRICE ===
        logging.info(f"📊 Step 1: Getting market price...")
        
        tick = None
        for attempt in range(3):
            with mt5_lock:
                tick = mt5.symbol_info_tick(symbol)
            if tick:
                break
            logging.warning(f"⚠️ Tick attempt {attempt+1}/3 failed, retrying...")
            time.sleep(0.5)
        
        if not tick:
            logging.error(f"❌ No tick data for {symbol} after 3 attempts")
            return None
        
        # === DETERMINE EXECUTION DIRECTION ===
        execution_direction = decision.get('execution_direction') or decision.get('direction')
        if not execution_direction:
            logging.error(f"❌ No execution direction specified")
            return None
        
        # === GET ENTRY PRICE ===
        if execution_direction == 'buy':
            price = float(tick.ask)
            logging.info(f"✅ BUY order - Entry price: {price:.5f} (ask)")
        else:
            price = float(tick.bid)
            logging.info(f"✅ SELL order - Entry price: {price:.5f} (bid)")
        
        if price <= 0:
            logging.error(f"❌ Invalid price: {price}")
            return None
        
        # === GET ATR ===
        logging.info(f"")
        logging.info(f"📏 Step 2: Calculating ATR for stop placement...")
        
        atr = get_atr(symbol, TRADING_CONFIG['atr_period'], TRADING_CONFIG['trend_timeframe'])
        
        if atr and atr > 0:
            atr_pct = (atr / price) * 100
            logging.info(f"✅ ATR: {atr:.5f} ({atr_pct:.3f}% of price)")
        else:
            logging.warning(f"⚠️ ATR calculation failed or zero, using fallback method")
        
        # ============================================================
        # === CALCULATE SL/TP WITH REGIME ADJUSTMENTS ===
        # ============================================================
        logging.info(f"")
        logging.info(f"🎯 Step 3: Calculating SL/TP with regime adjustments...")
        
        # Get regime information
        regime_name = decision.get('market_regime', 'unknown')
        regime_params = decision.get('regime_params', {})
        
        logging.info(f"   Current regime: {regime_name.upper()}")
        
        # Check if using ML predictions
        if TRADING_CONFIG['use_ml_predictions'] and ML_CONFIG['enabled'] and ml_model.is_trained:
            logging.info(f"   Using ML-based SL/TP prediction...")
            
            market_state = {
                'trends': get_multi_timeframe_trend(symbol),
                'structures': [s[0] for s in parsed.get('structures_detected', [])],
                'confidence': decision.get('final_confidence', 'MEDIUM'),
                'regime': regime_name  # Include regime in ML features
            }
            
            sl, tp = ml_model.predict_sl_tp(market_state, decision, price, execution_direction)
            
            logging.info(f"   ML predicted SL: {sl:.5f}")
            logging.info(f"   ML predicted TP: {tp:.5f}")
            
            # Apply regime adjustments to ML predictions
            if atr and atr > 0:
                current_sl_distance = abs(price - sl)
                current_tp_distance = abs(price - tp)
                
                current_sl_mult = current_sl_distance / atr
                current_tp_mult = current_tp_distance / atr
                
                if regime_params:
                    regime_sl_adj = regime_params.get('atr_mult_sl', 1.0)
                    regime_tp_adj = regime_params.get('atr_mult_tp', 1.0)
                    
                    adjusted_sl_mult = current_sl_mult * regime_sl_adj
                    adjusted_tp_mult = current_tp_mult * regime_tp_adj
                    
                    if execution_direction == 'buy':
                        sl = price - (atr * adjusted_sl_mult)
                        tp = price + (atr * adjusted_tp_mult)
                    else:
                        sl = price + (atr * adjusted_sl_mult)
                        tp = price - (atr * adjusted_tp_mult)
                    
                    logging.info(f"   Regime adjustment applied to ML predictions:")
                    logging.info(f"     ML SL mult: {current_sl_mult:.2f} → {adjusted_sl_mult:.2f} (×{regime_sl_adj:.2f})")
                    logging.info(f"     ML TP mult: {current_tp_mult:.2f} → {adjusted_tp_mult:.2f} (×{regime_tp_adj:.2f})")
                    logging.info(f"   Final SL: {sl:.5f}")
                    logging.info(f"   Final TP: {tp:.5f}")
        
        else:
            # === STANDARD ATR-BASED SL/TP WITH REGIME ADJUSTMENTS ===
            logging.info(f"   Using ATR-based SL/TP calculation...")
            
            if not atr or atr <= 0:
                # Fallback to percentage-based
                logging.warning(f"   ⚠️ No ATR available, using percentage fallback")
                
                if execution_direction == 'buy':
                    sl = float(price * 0.98)
                    tp = float(price * 1.03)
                else:
                    sl = float(price * 1.02)
                    tp = float(price * 0.97)
                
                logging.info(f"   Fallback SL: {sl:.5f}")
                logging.info(f"   Fallback TP: {tp:.5f}")
            
            else:
                # === GET BASE MULTIPLIERS ===
                # Use symbol-specific ATR multipliers
                symbol_config = get_symbol_config(symbol)
                base_sl_mult = float(symbol_config['atr_multiplier_sl'])
                base_tp_mult = float(symbol_config['atr_multiplier_tp'])
                
                logging.info(f"   Symbol base multipliers:")
                logging.info(f"     Base SL: {base_sl_mult:.2f}x ATR")
                logging.info(f"     Base TP: {base_tp_mult:.2f}x ATR")
                
                # ============================================================
                # === APPLY REGIME ADJUSTMENTS ===
                # ============================================================
                sl_mult = base_sl_mult
                tp_mult = base_tp_mult
                
                if regime_params:
                    regime_sl_adj = regime_params.get('atr_mult_sl', 1.0)
                    regime_tp_adj = regime_params.get('atr_mult_tp', 1.0)
                    
                    sl_mult = base_sl_mult * regime_sl_adj
                    tp_mult = base_tp_mult * regime_tp_adj
                    
                    logging.info(f"")
                    logging.info(f"   🎯 Regime adjustments ({regime_name}):")
                    logging.info(f"     SL: {base_sl_mult:.2f} × {regime_sl_adj:.2f} = {sl_mult:.2f}x ATR")
                    logging.info(f"     TP: {base_tp_mult:.2f} × {regime_tp_adj:.2f} = {tp_mult:.2f}x ATR")
                    
                    # Explain the adjustment
                    if regime_sl_adj > 1.0:
                        logging.info(f"     ℹ️  Wider SL due to {regime_name} (more room needed)")
                    elif regime_sl_adj < 1.0:
                        logging.info(f"     ℹ️  Tighter SL due to {regime_name} (less room needed)")
                    
                    if regime_tp_adj > 1.0:
                        logging.info(f"     ℹ️  Larger TP due to {regime_name} (bigger moves expected)")
                    elif regime_tp_adj < 1.0:
                        logging.info(f"     ℹ️  Smaller TP due to {regime_name} (limited moves expected)")
                else:
                    logging.info(f"   No regime adjustments (using base multipliers)")
                
                # ============================================================
                # === APPLY CONFIDENCE ADJUSTMENTS ===
                # ============================================================
                confidence = decision.get('final_confidence', 'MEDIUM')
                
                logging.info(f"")
                logging.info(f"   📊 Confidence adjustments ({confidence}):")
                
                original_sl_mult = sl_mult
                original_tp_mult = tp_mult
                
                if confidence == 'VERY_HIGH':
                    sl_mult *= 0.8   # Tighter stop
                    tp_mult *= 1.2   # Bigger target
                    logging.info(f"     Very high confidence → tighter SL, bigger TP")
                elif confidence == 'HIGH':
                    sl_mult *= 0.9
                    tp_mult *= 1.1
                    logging.info(f"     High confidence → slightly tighter SL, slightly bigger TP")
                elif confidence == 'MEDIUM':
                    logging.info(f"     Medium confidence → no adjustment")
                elif confidence == 'LOW':
                    sl_mult *= 1.1   # Wider stop (contrarian needs room)
                    tp_mult *= 0.9   # Smaller target
                    logging.info(f"     Low confidence (contrarian) → wider SL, smaller TP")
                elif confidence == 'VERY_LOW':
                    sl_mult *= 1.2
                    tp_mult *= 0.8
                    logging.info(f"     Very low confidence (contrarian) → much wider SL, much smaller TP")
                
                if sl_mult != original_sl_mult or tp_mult != original_tp_mult:
                    logging.info(f"     SL: {original_sl_mult:.2f} → {sl_mult:.2f}x ATR")
                    logging.info(f"     TP: {original_tp_mult:.2f} → {tp_mult:.2f}x ATR")
                
                # ============================================================
                # === CALCULATE FINAL SL/TP PRICES ===
                # ============================================================
                logging.info(f"")
                logging.info(f"   💰 Final calculation:")
                logging.info(f"     Entry:  {price:.5f}")
                logging.info(f"     ATR:    {atr:.5f}")
                logging.info(f"     SL mult: {sl_mult:.2f}x")
                logging.info(f"     TP mult: {tp_mult:.2f}x")
                
                if execution_direction == 'buy':
                    sl = float(price - atr * sl_mult)
                    tp = float(price + atr * tp_mult)
                    
                    sl_distance = price - sl
                    tp_distance = tp - price
                else:
                    sl = float(price + atr * sl_mult)
                    tp = float(price - atr * tp_mult)
                    
                    sl_distance = sl - price
                    tp_distance = price - tp
                
                # Calculate R:R
                risk_reward_ratio = tp_distance / sl_distance if sl_distance > 0 else 0
                
                logging.info(f"     ─────────────────────────")
                logging.info(f"     SL: {sl:.5f} (risk: {sl_distance:.5f})")
                logging.info(f"     TP: {tp:.5f} (reward: {tp_distance:.5f})")
                logging.info(f"     R:R ratio: 1:{risk_reward_ratio:.2f}")
        
        # ============================================================
        # === VALIDATE SL/TP ===
        # ============================================================
        logging.info(f"")
        logging.info(f"🔍 Step 4: Validating SL/TP placement...")
        
        # Ensure SL is on correct side of price
        if execution_direction == 'buy':
            if sl >= price:
                old_sl = sl
                sl = float(price * 0.995)
                logging.warning(f"⚠️ SL was above entry for BUY! Adjusted: {old_sl:.5f} → {sl:.5f}")
            if tp <= price:
                old_tp = tp
                tp = float(price * 1.01)
                logging.warning(f"⚠️ TP was below entry for BUY! Adjusted: {old_tp:.5f} → {tp:.5f}")
        else:
            if sl <= price:
                old_sl = sl
                sl = float(price * 1.005)
                logging.warning(f"⚠️ SL was below entry for SELL! Adjusted: {old_sl:.5f} → {sl:.5f}")
            if tp >= price:
                old_tp = tp
                tp = float(price * 0.99)
                logging.warning(f"⚠️ TP was above entry for SELL! Adjusted: {old_tp:.5f} → {tp:.5f}")
        
        logging.info(f"✅ SL/TP validation passed")
        logging.info(f"   Final SL: {sl:.5f}")
        logging.info(f"   Final TP: {tp:.5f}")
        
        # ============================================================
        # === CALCULATE LOT SIZE ===
        # ============================================================
        logging.info(f"")
        logging.info(f"💼 Step 5: Calculating position size...")
        
        with mt5_lock:
            info = mt5.symbol_info(symbol)
        
        if not info:
            logging.error(f"❌ Symbol info not found for {symbol}")
            return None
        
        sl_points = abs(price - sl) / info.point
        
        logging.info(f"   SL distance: {sl_points:.0f} points")
        
        base_lot = calculate_lot_size(
            symbol, 
            TRADING_CONFIG['risk_percent'], 
            sl_points,
            decision['final_confidence'], 
            decision.get('total_score', 50)
        )
        
        logging.info(f"   Base lot size: {base_lot:.2f}")
        
        # Apply position sizing multiplier (includes regime risk adjustment)
        lot = float(base_lot * decision.get('position_sizing_multiplier', 1.0))
        lot = max(info.volume_min, min(info.volume_max, lot))
        
        logging.info(f"   Position multiplier: {decision.get('position_sizing_multiplier', 1.0):.2f}x")
        logging.info(f"   Final lot size: {lot:.2f}")
        logging.info(f"   Volume limits: min={info.volume_min:.2f}, max={info.volume_max:.2f}")
        
        # Store in decision
        decision.update({'lot_size': lot, 'sl': sl, 'tp': tp})
        
        # ============================================================
        # === CREATE TRADE COMMENT ===
        # ============================================================
        logging.info(f"")
        logging.info(f"📝 Step 6: Creating trade comment...")
        
        features = []
        features.append(decision.get('final_confidence', 'MED')[:3])
        features.append(decision.get('trade_type', 'DIR')[:3])
        features.append(regime_name[:3].upper())  # Add regime to comment
        
        if TRADING_CONFIG['use_trailing_stops']:
            features.append('TRAIL')
        if TRADING_CONFIG['use_partial_profits']:
            features.append('PART')
        if TRADING_CONFIG['use_ml_predictions']:
            features.append('ML')
        
        full_comment = f"SMC_{'_'.join(features)}"
        
        logging.info(f"   Comment: {full_comment}")
        
        # ============================================================
        # === SEND ORDER TO MT5 ===
        # ============================================================
        logging.info(f"")
        logging.info(f"📤 Step 7: Sending order to MT5...")
        
        result = open_trade(symbol, execution_direction, lot, sl, tp, full_comment)
        
        if result is None:
            logging.error(f"❌ Trade execution returned None")
            return None
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logging.error(f"❌ Trade execution failed: {result.retcode} - {result.comment}")
            return None
        
        # ============================================================
        # === TRADE SUCCESSFUL ===
        # ============================================================
        logging.info(f"")
        logging.info(f"{'=' * 80}")
        logging.info(f"✅ TRADE EXECUTED SUCCESSFULLY")
        logging.info(f"{'=' * 80}")
        logging.info(f"Ticket:     #{result.order}")
        logging.info(f"Symbol:     {symbol}")
        logging.info(f"Direction:  {execution_direction.upper()}")
        logging.info(f"Lot size:   {result.volume:.2f}")
        logging.info(f"Entry:      {result.price:.5f}")
        logging.info(f"SL:         {sl:.5f}")
        logging.info(f"TP:         {tp:.5f}")
        logging.info(f"Regime:     {regime_name.upper()}")
        logging.info(f"Comment:    {full_comment}")
        logging.info(f"{'=' * 80}")
        
        # ============================================================
        # === SETUP TRACKING ===
        # ============================================================
        
        # MFE/MAE tracking
        metadata = {
            'structure': decision.get('structure_name', 'unknown'),
            'confidence': decision.get('final_confidence', 'MEDIUM'),
            'trade_type': decision.get('trade_type', 'DIRECTIONAL'),
            'symbol': symbol,
            'mtf_score': decision.get('mtf_score', 0),
            'zone_score': decision.get('zone_score', 0),
            'structure_name': decision.get('structure_name'),
            'regime': regime_name,  # NEW: Track regime
            'regime_sl_adj': regime_params.get('atr_mult_sl', 1.0),
            'regime_tp_adj': regime_params.get('atr_mult_tp', 1.0)
        }
        
        direction = 'buy' if execution_direction == 'buy' else 'sell'
        best_price_tracker.start_tracking(
            ticket=result.order,
            entry_price=result.price,
            direction=direction,
            metadata=metadata
        )
        
        # Position tracker
        position_tracker[result.order] = {
            'trade_type': decision.get('trade_type', 'DIRECTIONAL'),
            'confidence': decision.get('final_confidence', 'MEDIUM'),
            'opened_at': datetime.now(),
            'symbol': symbol,
            'direction': execution_direction,
            'regime': regime_name  # NEW: Track regime
        }
        
        # Trailing stop manager
        trailing_manager.trade_open_times[result.order] = datetime.now()
        
        # ============================================================
        # === QUEUE FOR LEARNING ===
        # ============================================================
        learning_data = {
            'decision': decision,
            'result': {
                'ticket': result.order,
                'price': result.price,
                'volume': result.volume,
                'retcode': result.retcode,
                'profit': 0,
                'timestamp': datetime.now().isoformat(),
                'atr': atr,
                'entry_price': price,
                'direction': execution_direction,
                'regime': regime_name  # NEW: Include regime
            },
            'market_state': {
                'symbol': symbol,
                'trends': get_multi_timeframe_trend(symbol),
                'structures': [s[0] for s in parsed.get('structures_detected', [])],
                'confidence': decision.get('final_confidence', 'MEDIUM'),
                'regime': {  # NEW: Full regime data
                    'name': regime_name,
                    'params': regime_params,
                    'data': decision.get('regime_data', {})
                }
            }
        }
        
        with learning_lock:
            pending_learning_queue.append(learning_data)
        
        # Save memory immediately
        trading_memory.save_memory()
        
        logging.info(f"📚 Trade queued for learning (ticket: {result.order})")
        
        return result
        
    except Exception as e:
        logging.error(f"❌ Error in execute_trade_from_alert: {e}")
        logging.error(f"Traceback: {traceback.format_exc()}")
        return None

# ===== open_trade() FUNCTION =====
def open_trade(symbol, direction, volume, sl, tp, comment):
    """Open a trade with MT5"""
    try:
        logging.info(f"[TRADE] Opening {direction} trade on {symbol}")
        
        with mt5_lock:
            symbol_info = mt5.symbol_info(symbol)
        
        if symbol_info is None:
            logging.error(f"[TRADE] Symbol {symbol} not found")
            return None
        
        if not symbol_info.visible:
            logging.info(f"[TRADE] Adding {symbol} to Market Watch...")
            with mt5_lock:
                result = mt5.symbol_select(symbol, True)
            
            if not result:
                logging.error(f"[TRADE] Failed to add {symbol} to Market Watch")
                return None
            
            time.sleep(1)
            
            with mt5_lock:
                symbol_info = mt5.symbol_info(symbol)
            
            if not symbol_info or not symbol_info.visible:
                logging.error(f"[TRADE] Symbol {symbol} still not visible after adding")
                return None
            
            logging.info(f"[TRADE] Symbol {symbol} successfully added to Market Watch")
        
        with mt5_lock:
            tick = mt5.symbol_info_tick(symbol)
        
        if not tick:
            logging.error(f"[TRADE] No tick data for {symbol}")
            return None
        
        if direction == 'buy':
            price = float(tick.ask)
            order_type = mt5.ORDER_TYPE_BUY
        else:
            price = float(tick.bid)
            order_type = mt5.ORDER_TYPE_SELL
        
        volume = float(volume)
        sl = float(sl)
        tp = float(tp)
        price = float(price)
        
        def normalize_price(p, info):
            if info.trade_tick_size > 0:
                return round(p / info.trade_tick_size) * info.trade_tick_size
            return round(p, info.digits)
        
        price = normalize_price(price, symbol_info)
        sl = normalize_price(sl, symbol_info)
        tp = normalize_price(tp, symbol_info)
        
        if symbol_info.volume_step > 0:
            volume = round(volume / symbol_info.volume_step) * symbol_info.volume_step
        else:
            volume = round(volume, 2)
        
        if volume < symbol_info.volume_min:
            volume = symbol_info.volume_min
            logging.warning(f"[TRADE] Volume adjusted to minimum: {volume}")
        
        logging.info(f"[TRADE] Normalized - Price={price}, SL={sl}, TP={tp}, Vol={volume}")
        
        if len(comment) > 31:
            comment = comment[:31]
        
        filling_type = symbol_info.filling_mode
        
        if filling_type & 0x01:
            type_filling = mt5.ORDER_FILLING_FOK
        elif filling_type & 0x02:
            type_filling = mt5.ORDER_FILLING_IOC
        else:
            type_filling = mt5.ORDER_FILLING_RETURN
        
        logging.info(f"[TRADE] Using filling mode: {type_filling}")
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": TRADING_CONFIG['slippage'],
            "magic": TRADING_CONFIG['magic_number'],
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": type_filling,
        }
        
        logging.info(f"[TRADE] Sending order: {request}")
        
        with mt5_lock:
            result = mt5.order_send(request)
        
        if result is None:
            logging.error("[TRADE] order_send returned None")
            with mt5_lock:
                error = mt5.last_error()
            logging.error(f"[TRADE] MT5 Error: {error}")
            return None
        
        logging.info(f"[TRADE] Result: retcode={result.retcode}, comment={result.comment}")
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logging.error(f"[TRADE] Failed: {result.retcode} - {result.comment}")
            with mt5_lock:
                error = mt5.last_error()
            logging.error(f"[TRADE] MT5 Last Error: {error}")
        
        return result
        
    except Exception as e:
        logging.error(f"[TRADE] Exception: {e}")
        logging.error(f"[TRADE] Traceback: {traceback.format_exc()}")
        return None

# ===== STRUCTURE HISTORY UPDATE =====

def update_structure_history(decision, result):
    """Update structure history with learning capabilities"""
    structure_name = decision.get('structure_name', '')
    if structure_name:
        base_name = structure_name.split('_')[0] if '_' in structure_name else structure_name
        if base_name in structure_history:
            structure_history[base_name]['trades'] += 1
            
            if hasattr(result, 'profit') and result.profit > 0:
                structure_history[base_name]['wins'] += 1
                stats['consecutive_losses'] = 0
                stats['consecutive_wins'] += 1
            else:
                stats['consecutive_losses'] += 1
                stats['consecutive_wins'] = 0
            
            recent_trades = structure_history[base_name].get('recent_trades', [])
            recent_trades.append(result.profit > 0 if hasattr(result, 'profit') else False)
            if len(recent_trades) > 10:
                recent_trades.pop(0)
            
            structure_history[base_name]['recent_trades'] = recent_trades
            
            if len(recent_trades) >= 5:
                win_rate_recent = sum(recent_trades) / len(recent_trades)
                if win_rate_recent > 0.7:
                    if 'dynamic_bonus' not in structure_history[base_name]:
                        structure_history[base_name]['dynamic_bonus'] = 0
                    structure_history[base_name]['dynamic_bonus'] = min(
                        10, structure_history[base_name]['dynamic_bonus'] + 1
                    )
                elif win_rate_recent < 0.3:
                    if 'dynamic_bonus' in structure_history[base_name]:
                        structure_history[base_name]['dynamic_bonus'] = max(
                            -5, structure_history[base_name]['dynamic_bonus'] - 1
                        )

# ===== POSITION MANAGEMENT WITH ML, TRAILING & PARTIAL PROFITS =====

def manage_open_positions():
    """Smart position management with ML, trailing stops, and partial profits"""
    with mt5_lock:
        positions = mt5.positions_get()
    
    if not positions:
        return
    
    for pos in positions:
        update_mfe_mae_tracking(pos)
        
        trailing_manager.check_auto_close_timer(pos)
        
        trailing_manager.update_trailing_stop(pos)
        
        trailing_manager.check_partial_profits(pos)
        
        if ML_CONFIG['enabled'] and ml_model.is_trained:
            adjust_tp_with_ml(pos)

def adjust_tp_with_ml(position):
    """Adjust TP based on ML predictions"""
    try:
        ticket = position.ticket
        symbol = position.symbol
        direction = 'buy' if position.type == mt5.ORDER_TYPE_BUY else 'sell'
        entry = position.price_open
        current = position.price_current
        current_tp = position.tp
        
        if (direction == 'buy' and current > entry * 1.01) or \
           (direction == 'sell' and current < entry * 0.99):
            return
        
        market_state = {
            'trends': get_multi_timeframe_trend(symbol),
            'structures': [],
            'confidence': 'MEDIUM'
        }
        
        decision_data = {
            'mtf_score': 60,
            'zone_score': 60,
            'structure_score': 30,
            'final_confidence': 'MEDIUM',
            'symbol': symbol
        }
        
        new_tp = ml_model.predict_sl_tp(market_state, decision_data, entry, direction)[1]
        
        with mt5_lock:
            symbol_info = mt5.symbol_info(symbol)
        
        if symbol_info and abs(new_tp - current_tp) > symbol_info.point * 20:
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "position": ticket,
                "sl": position.sl,
                "tp": new_tp
            }
            with mt5_lock:
                result = mt5.order_send(request)
            
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                logging.info(f"ML adjusted TP for {ticket}: {current_tp:.5f} -> {new_tp:.5f}")
                
    except Exception as e:
        logging.error(f"ML TP adjustment error: {e}")

def get_open_positions():
    try:
        with mt5_lock:
            positions = mt5.positions_get()
        return [{
            'ticket': p.ticket,
            'symbol': p.symbol,
            'type': 'BUY' if p.type == 0 else 'SELL',
            'volume': p.volume,
            'open_price': p.price_open,
            'current_price': p.price_current,
            'profit': p.profit,
            'sl': p.sl,
            'tp': p.tp,
            'comment': p.comment
        } for p in positions] if positions else []
    except:
        return []

def position_manager_loop():
    logging.info("Position manager started")
    while True:
        try:
            if TRADING_CONFIG['enabled']:
                manage_open_positions()
            time.sleep(30)
        except Exception as e:
            logging.error(f"Manager error: {e}")
            time.sleep(60)

# ===== FLASK ROUTES =====

@app.route('/')
def home():
    try:
        account = get_account_info()
        positions = get_open_positions()
        dd = ((INITIAL_BALANCE - account['equity']) / INITIAL_BALANCE) * 100 if INITIAL_BALANCE and account else 0
        
        # Get symbols with trade history for protection status
        protected_symbols = auto_manager.get_symbols_with_trade_history()
        
        # Count structures tracked per symbol
        structures_tracked_per_symbol = {}
        for symbol, perf in symbol_structure_performance.items():
            structures_with_data = sum(1 for struct in ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                                                       'order_block', 'equal_hl', 'fvg'] 
                                     if perf[struct]['trades'] > 0)
            if structures_with_data > 0:
                structures_tracked_per_symbol[symbol] = structures_with_data
        
        return jsonify({
            'status': 'MT5 Trading Server v11.0 - SYMBOL-SPECIFIC STRUCTURE OPTIMIZATION',
            'version': 'Identifies winning systems per symbol and trades only those',
            'mt5_connected': account is not None,
            'trading_enabled': TRADING_CONFIG['enabled'],
            'self_learning_enabled': TRADING_CONFIG['self_learning']['enabled'],
            'contrarian_trading_enabled': TRADING_CONFIG['contrarian_trading']['enabled'],
            'ml_enabled': ML_CONFIG['enabled'],
            'trailing_stops_enabled': TRADING_CONFIG['use_trailing_stops'],
            'partial_profits_enabled': TRADING_CONFIG['use_partial_profits'],
            'parameter_updates_enabled': True,
            'symbol_specific_structure_optimization': True,
            'protection_status': {
                'symbols_protected': len(protected_symbols),
                'protection_active': True,
                'note': 'Symbols with trade history are PROTECTED from auto-removal'
            },
            'mfe_mae_tracking': {
                'enabled': True,
                'completed_trades': len(best_price_tracker.completed_trades),
                'active_tracking': len(best_price_tracker.tracked_positions)
            },
            'per_symbol_learning': {
                'enabled': True,
                'symbols_configured': len(SYMBOL_CONFIGS),
                'symbols_protected': len(protected_symbols),
                'stock_symbols_added': all(s in SYMBOL_CONFIGS for s in ['AAPLm', 'MSFTm', 'NVDAm', 'TSLAm', 'GBPJPYm'])
            },
            'symbol_structure_tracking': {
                'enabled': True,
                'symbols_tracked': len(symbol_structure_performance),
                'structures_tracked_per_symbol': structures_tracked_per_symbol,
                'best_structures_identified': sum(1 for perf in symbol_structure_performance.values() 
                                                 if len(perf.get('best_structures', [])) > 0)
            },
            'auto_management': {
                'enabled': True,
                'last_run': auto_manager.last_optimization.isoformat(),
                'protection_active': True,
                'changes_last_run': len(auto_manager.changes_made),
                'parameter_updates': True,
                'structure_auto_management': TRADING_CONFIG['structure_auto_management']['enabled'],
                'note': 'AUTO-MANAGER NOW IDENTIFIES BEST STRUCTURES PER SYMBOL'
            },
            'account': account,
            'open_positions': len(positions),
            'daily_trades': daily_trades,
            'daily_pnl': daily_pnl,
            'drawdown_pct': dd,
            'statistics': stats,
            'trading_rules': TRADING_CONFIG['contrarian_trading']['rules'],
            'learning_stats': {
                'memory_size': len(trading_memory.trades),
                'optimization_rounds': learning_engine.optimization_rounds,
                'param_history_count': len(trading_memory.param_history),
                'pending_learning_queue': len(pending_learning_queue),
                'ml_trained': ml_model.is_trained,
                'ml_training_samples': len(ml_model.training_data)
            }
        })
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)})

@app.route('/webhook', methods=['POST', 'GET'])
def webhook():
    try:
        global daily_trades, daily_pnl, last_reset_date
        
        today = datetime.now().date()
        if today != last_reset_date:
            daily_trades = 0
            daily_pnl = 0.0
            last_reset_date = today
        
        if request.method == 'GET':
            return jsonify({'status': 'Webhook ready', 'trading': TRADING_CONFIG['enabled']})
        
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data'}), 400
        
        data['received_at'] = datetime.now().isoformat()
        alert_history.append(data)
        stats['total_alerts'] += 1
        
        logging.info(f"Alert received: {data.get('symbol')}")
        
        if not mt5.terminal_info():
            logging.error("MT5 not connected, attempting to reconnect")
            if not initialize_mt5():
                return jsonify({'error': 'MT5 not connected'}), 500
        
        if not TRADING_CONFIG['enabled']:
            return jsonify({'status': 'logged', 'message': 'Trading disabled'})
        
        decision = process_alert_for_trading(data)
        
        if decision['should_trade']:
            trade_type = decision.get('trade_type', 'DIRECTIONAL')
            confidence = decision.get('final_confidence', 'MEDIUM')
            logging.info(f"APPROVED {trade_type} TRADE: {confidence} confidence")
            logging.info(f"  Signal: {decision['signal_direction']} → Execute: {decision['execution_direction']}")
            logging.info(f"  Reason: {decision['reason']}")
            
            result = execute_trade_from_alert(data, decision)
            
            if result is not None and hasattr(result, 'retcode') and result.retcode == mt5.TRADE_RETCODE_DONE:
                daily_trades += 1
                stats['successful_trades'] += 1
                stats['total_trades'] += 1
                
                trade_type = decision.get('trade_type', 'DIRECTIONAL')
                stats['trade_types'][trade_type] += 1
                
                if decision['execution_direction'] == 'buy':
                    stats['bullish_trades'] += 1
                else:
                    stats['bearish_trades'] += 1
                
                confidence = decision.get('final_confidence', 'MEDIUM')
                
                if trade_type == 'DIRECTIONAL':
                    if confidence == 'VERY_HIGH':
                        stats['high_confidence_total'] += 1
                        stats['high_confidence_wins'] += 1
                    elif confidence == 'HIGH':
                        stats['high_confidence_total'] += 1
                        stats['high_confidence_wins'] += 1
                    elif confidence == 'MEDIUM':
                        stats['medium_confidence_total'] += 1
                        stats['medium_confidence_wins'] += 1
                elif trade_type == 'CONTRARIAN':
                    stats['contrarian_total'] += 1
                    stats['contrarian_wins'] += 1
                    if confidence == 'LOW':
                        stats['low_confidence_total'] += 1
                        stats['low_confidence_wins'] += 1
                    elif confidence == 'VERY_LOW':
                        stats['low_confidence_total'] += 1
                        stats['low_confidence_wins'] += 1
                
                update_structure_history(decision, result)
                
                trade_record = {
                    'timestamp': datetime.now().isoformat(),
                    'symbol': decision.get('symbol'),
                    'signal_direction': decision.get('signal_direction'),
                    'execution_direction': decision.get('execution_direction'),
                    'trade_type': trade_type,
                    'lot_size': decision.get('lot_size'),
                    'entry_price': result.price,
                    'sl': decision.get('sl'),
                    'tp': decision.get('tp'),
                    'ticket': result.order,
                    'confidence': confidence,
                    'total_score': decision.get('total_score'),
                    'structure_score': decision.get('structure_score'),
                    'mtf_score': decision.get('mtf_score'),
                    'zone_score': decision.get('zone_score'),
                    'structure': decision.get('structure_name'),
                    'mtf_confidence': decision.get('mtf_confidence'),
                    'zone_confidence': decision.get('zone_details', {}).get('confidence'),
                    'features': {
                        'trailing_stops': TRADING_CONFIG['use_trailing_stops'],
                        'partial_profits': TRADING_CONFIG['use_partial_profits'],
                        'ml_used': TRADING_CONFIG['use_ml_predictions'],
                        'mfe_mae_tracking': True,
                        'symbol_specific_structures': True
                    }
                }
                trade_history.append(trade_record)
                
                return jsonify({
                    'status': 'success',
                    'trade_type': trade_type,
                    'signal_direction': decision.get('signal_direction'),
                    'execution_direction': decision.get('execution_direction'),
                    'confidence': confidence,
                    'ticket': result.order,
                    'details': trade_record
                })
            else:
                stats['failed_trades'] += 1
                stats['total_trades'] += 1
                
                error_msg = "Unknown error"
                if result is None:
                    error_msg = "Trade execution returned None - check MT5 connection and symbol"
                elif hasattr(result, 'comment'):
                    error_msg = result.comment
                
                logging.error(f"Trade execution failed: {error_msg}")
                
                return jsonify({
                    'status': 'failed',
                    'trade_type': decision.get('trade_type'),
                    'error': error_msg,
                    'confidence': decision.get('final_confidence', 'MEDIUM')
                })
        else:
            rejection_history.append({
                'timestamp': datetime.now().isoformat(),
                'symbol': data.get('symbol'),
                'reason': decision['reason'],
                'score': decision.get('total_score', 0),
                'confidence': decision.get('final_confidence', 'VERY_LOW')
            })
            stats['rejected_trades'] += 1
            logging.info(f"REJECTED: {decision['reason']}")
            
            return jsonify({
                'status': 'rejected',
                'reason': decision['reason'],
                'score': decision.get('total_score', 0),
                'confidence': decision.get('final_confidence', 'VERY_LOW')
            })
            
    except Exception as e:
        logging.error(f"Webhook error: {e}")
        return jsonify({'error': str(e)}), 500

# ===== NEW: STRUCTURE THRESHOLD OPTIMIZATION ENDPOINTS =====

@app.route('/auto_threshold_stats', methods=['GET'])
def get_auto_threshold_stats():
    """Get auto-threshold optimization statistics"""
    if not structure_threshold_optimizer:
        return jsonify({'error': 'StructureThresholdOptimizer not available'}), 400
    
    recommendation = structure_threshold_optimizer.get_current_recommendation(trading_memory.trades)
    
    return jsonify({
        'status': 'success',
        'current_thresholds': TRADING_CONFIG['structure_auto_management'],
        'recommendation': recommendation,
        'optimization_history': structure_threshold_optimizer.get_optimization_history(5) if hasattr(structure_threshold_optimizer, 'get_optimization_history') else [],
        'eligible_for_optimization': len(trading_memory.trades) >= 100,
        'last_optimization': structure_threshold_optimizer.last_optimization.isoformat() if structure_threshold_optimizer.last_optimization else None
    })

@app.route('/force_threshold_optimization', methods=['POST'])
def force_threshold_optimization():
    """Manually trigger threshold optimization"""
    if not structure_threshold_optimizer:
        return jsonify({'error': 'StructureThresholdOptimizer not available'}), 400
    
    if len(trading_memory.trades) < 50:
        return jsonify({'error': 'Need at least 50 trades'}), 400
    
    result = structure_threshold_optimizer.optimize(trading_memory.trades)
    
    if result:
        return jsonify({
            'success': True,
            'message': 'Threshold optimization completed',
            'new_thresholds': result,
            'applied': True
        })
    else:
        return jsonify({
            'success': False,
            'message': 'Optimization could not be completed'
        })

@app.route('/reset_structure_thresholds', methods=['POST'])
def reset_structure_thresholds():
    """Reset structure thresholds to defaults"""
    TRADING_CONFIG['structure_auto_management'].update({
        'enable_threshold': 0.55,
        'disable_threshold': 0.40,
        'min_trades_for_decision': 10,
        'boost_multiplier': 1.5,
        'reduce_multiplier': 0.5
    })
    
    return jsonify({
        'success': True,
        'message': 'Structure thresholds reset to defaults',
        'current_thresholds': TRADING_CONFIG['structure_auto_management']
    })
# ===== END NEW ENDPOINTS =====


@app.route('/toggle_auto_close', methods=['POST'])
def toggle_auto_close():
    """Enable/disable auto-close timer"""
    data = request.get_json()
    if data and 'enabled' in data:
        TRADING_CONFIG['enable_auto_close_timer'] = bool(data['enabled'])
        logging.info(f"Auto-close timer {'ENABLED' if TRADING_CONFIG['enable_auto_close_timer'] else 'DISABLED'}")
        return jsonify({
            'success': True, 
            'auto_close_enabled': TRADING_CONFIG['enable_auto_close_timer'],
            'auto_close_directional_hours': TRADING_CONFIG['auto_close_directional_hours'],
            'auto_close_contrarian_hours': TRADING_CONFIG['auto_close_contrarian_hours']
        })
    return jsonify({'error': 'Missing enabled parameter'}), 400

@app.route('/update_auto_close_hours', methods=['POST'])
def update_auto_close_hours():
    """Update auto-close timer duration for directional and/or contrarian trades"""
    data = request.get_json()
    updated = {}
    
    if 'directional_hours' in data:
        hours = float(data['directional_hours'])
        if 0.1 <= hours <= 24:
            TRADING_CONFIG['auto_close_directional_hours'] = hours
            updated['directional_hours'] = hours
            logging.info(f"Auto-close timer for DIRECTIONAL trades set to {hours} hours")
    
    if 'contrarian_hours' in data:
        hours = float(data['contrarian_hours'])
        if 0.1 <= hours <= 24:
            TRADING_CONFIG['auto_close_contrarian_hours'] = hours
            updated['contrarian_hours'] = hours
            logging.info(f"Auto-close timer for CONTRARIAN trades set to {hours} hours")
    
    if updated:
        return jsonify({
            'success': True,
            'updated': updated,
            'current_settings': {
                'directional_hours': TRADING_CONFIG['auto_close_directional_hours'],
                'contrarian_hours': TRADING_CONFIG['auto_close_contrarian_hours']
            }
        })
    
    return jsonify({'error': 'No valid parameters provided. Use directional_hours and/or contrarian_hours (0.1-24)'}), 400

@app.route('/get_auto_close_settings', methods=['GET'])
def get_auto_close_settings():
    """Get current auto-close settings"""
    return jsonify({
        'enabled': TRADING_CONFIG.get('enable_auto_close_timer', False),
        'directional_hours': TRADING_CONFIG.get('auto_close_directional_hours', 1.0),
        'contrarian_hours': TRADING_CONFIG.get('auto_close_contrarian_hours', 2.0)
    })

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get trading statistics"""
    account = get_account_info()
    positions = get_open_positions()
    
    if stats['total_trades'] > 0:
        win_rate = (stats['successful_trades'] / stats['total_trades']) * 100
    else:
        win_rate = 0
    
    if stats['high_confidence_total'] > 0:
        high_confidence_win_rate = (stats['high_confidence_wins'] / stats['high_confidence_total']) * 100
    else:
        high_confidence_win_rate = 0
    
    if stats['contrarian_total'] > 0:
        contrarian_win_rate = (stats['contrarian_wins'] / stats['contrarian_total']) * 100
    else:
        contrarian_win_rate = 0
    
    stats_data = {
        'account': account,
        'open_positions': len(positions),
        'positions': positions,
        'daily_stats': {
            'trades': daily_trades,
            'pnl': daily_pnl
        },
       'trading_config': {
    'enabled': TRADING_CONFIG['enabled'],
    'self_learning_enabled': TRADING_CONFIG['self_learning']['enabled'],
    'contrarian_enabled': TRADING_CONFIG['contrarian_trading']['enabled'],
    'ml_enabled': ML_CONFIG['enabled'],
    'trailing_stops_enabled': TRADING_CONFIG['use_trailing_stops'],
    'partial_profits_enabled': TRADING_CONFIG['use_partial_profits'],
    'ml_predictions_enabled': TRADING_CONFIG['use_ml_predictions'],
    'mfe_mae_tracking': True,
    'symbol_specific_structures': True,
    'structure_auto_management': TRADING_CONFIG['structure_auto_management']['enabled'],
    'auto_close_enabled': TRADING_CONFIG.get('enable_auto_close_timer', False),
    'auto_close_directional_hours': TRADING_CONFIG.get('auto_close_directional_hours', 1.0),
    'auto_close_contrarian_hours': TRADING_CONFIG.get('auto_close_contrarian_hours', 2.0),
    'risk_percent': TRADING_CONFIG['risk_percent'],
    'contrarian_rules': TRADING_CONFIG['contrarian_trading']['rules'],
    'allow_directional': TRADING_CONFIG.get('allow_directional_trades', True),
    'allow_contrarian': TRADING_CONFIG.get('allow_contrarian_trades', True),
    'allow_medium': TRADING_CONFIG.get('allow_medium_confidence_trades', True)
},         

      'performance_stats': {
            **stats,
            'win_rate': round(win_rate, 2),
            'high_confidence_win_rate': round(high_confidence_win_rate, 2),
            'contrarian_win_rate': round(contrarian_win_rate, 2)
        },
        'structure_history': structure_history,
        'alert_history': list(alert_history)[-10:],
        'trade_history': list(trade_history)[-10:],
        'rejection_history': list(rejection_history)[-10:],
        'mfe_mae_summary': {
            'completed_trades': len(best_price_tracker.completed_trades),
            'active_tracking': len(best_price_tracker.tracked_positions),
            'recent_insights': best_price_tracker.get_optimization_insights()
        },
        'symbol_structure_summary': {
            'total_symbols_tracked': len(symbol_structure_performance),
            'symbols_with_best_structures': sum(1 for perf in symbol_structure_performance.values() 
                                               if len(perf.get('best_structures', [])) > 0),
            'symbols_with_worst_structures': sum(1 for perf in symbol_structure_performance.values() 
                                                if len(perf.get('worst_structures', [])) > 0)
        }
    }
    
    return jsonify(stats_data)

@app.route('/debug_learning', methods=['GET'])
def debug_learning():
    """Debug endpoint to check learning thread and queue status"""
    import threading
    
    thread_list = []
    for thread in threading.enumerate():
        thread_list.append({
            'name': thread.name,
            'ident': thread.ident,
            'is_alive': thread.is_alive(),
            'daemon': thread.daemon
        })
    
    with learning_lock:
        queue_status = {
            'pending_learning_queue_size': len(pending_learning_queue),
            'oldest_item_time': pending_learning_queue[0]['result']['timestamp'] if pending_learning_queue else None,
            'newest_item_time': pending_learning_queue[-1]['result']['timestamp'] if pending_learning_queue else None,
            'sample_items': pending_learning_queue[:2] if len(pending_learning_queue) > 0 else []
        }
    
    memory_stats = {
        'total_trades_in_memory': len(trading_memory.trades),
        'mfe_completed_trades': len(best_price_tracker.completed_trades),
        'mfe_tracked_positions': len(best_price_tracker.tracked_positions),
        'last_trade_in_memory': trading_memory.trades[-1]['timestamp'] if trading_memory.trades else None
    }
    
    learning_thread_alive = any('async_learning_loop' in str(t['name']) for t in thread_list)
    
    return jsonify({
        'learning_thread_alive': learning_thread_alive,
        'all_threads': thread_list,
        'queue_status': queue_status,
        'memory_stats': memory_stats,
        'trading_memory_path': trading_memory.memory_path,
        'ml_model_trained': ml_model.is_trained,
        'current_time': datetime.now().isoformat(),
        'symbol_configs': {
            'total_symbols': len(SYMBOL_CONFIGS),
            'symbols': list(SYMBOL_CONFIGS.keys())
        },
        'symbol_structure_tracking': {
            'total_symbols': len(symbol_structure_performance),
            'symbols': list(symbol_structure_performance.keys())
        }
    })

@app.route('/ml_stats', methods=['GET'])
def get_ml_stats():
    """Get ML model statistics"""
    return jsonify({
        'ml_enabled': ML_CONFIG['enabled'],
        'model_trained': ml_model.is_trained,
        'training_samples': len(ml_model.training_data),
        'features_used': ML_CONFIG['features'],
        'config': {
            'min_samples_for_training': ML_CONFIG['min_samples_for_training'],
            'retrain_every_n_trades': ML_CONFIG['retrain_every_n_trades'],
            'prediction_confidence_threshold': ML_CONFIG['prediction_confidence_threshold']
        },
        'trailing_stops': {
            'enabled': TRADING_CONFIG['use_trailing_stops'],
            'start_at_r': TRADING_CONFIG['trailing_start_r'],
            'distance_atr': TRADING_CONFIG['trailing_distance_atr']
        },
        'partial_profits': {
            'enabled': TRADING_CONFIG['use_partial_profits'],
            'levels': TRADING_CONFIG['partial_exits']
        }
    })

@app.route('/learning_stats', methods=['GET'])
def learning_stats():
    """Get learning statistics"""
    recent_trades = trading_memory.trades[-50:] if trading_memory.trades else []
    recent_performance = learning_engine.calculate_performance_metrics(recent_trades)
    
    return jsonify({
        'memory_size': len(trading_memory.trades),
        'optimization_rounds': learning_engine.optimization_rounds,
        'pending_learning_queue': len(pending_learning_queue),
        'recent_performance': recent_performance,
        'param_history': trading_memory.param_history[-10:],
        'structure_effectiveness': {
            struct: {
                'win_rate': data['wins'] / max(data['trades'], 1),
                'trades': data['trades'],
                'dynamic_bonus': data.get('dynamic_bonus', 0),
                'recent_win_rate': sum(data.get('recent_trades', [])) / max(len(data.get('recent_trades', [])), 1) if data.get('recent_trades') else 0
            }
            for struct, data in structure_history.items()
        },
        'current_parameters': {
            'structure_scores': TRADING_CONFIG['structure_scores'],
            'mtf_weights': TRADING_CONFIG['mtf_scoring']['weights'],
            'confidence_thresholds': TRADING_CONFIG['mtf_scoring']['confidence_thresholds'],
            'contrarian_rules': TRADING_CONFIG['contrarian_trading']['rules'],
            'risk_by_confidence': TRADING_CONFIG['risk_by_confidence'],
            'trailing_settings': {
                'trailing_start_r': TRADING_CONFIG['trailing_start_r'],
                'trailing_distance_atr': TRADING_CONFIG['trailing_distance_atr']
            },
            'partial_exits': TRADING_CONFIG['partial_exits']
        },
        'mfe_mae_stats': {
            'completed_trades': len(best_price_tracker.completed_trades),
            'active_tracking': len(best_price_tracker.tracked_positions),
            'optimization_insights': best_price_tracker.get_optimization_insights()
        }
    })

@app.route('/contrarian_settings', methods=['GET'])
def contrarian_settings():
    """Get contrarian trading settings"""
    return jsonify({
        'contrarian_trading': TRADING_CONFIG['contrarian_trading'],
        'risk_by_confidence': TRADING_CONFIG['risk_by_confidence'],
        'current_stats': {
            'trade_types': stats['trade_types'],
            'mtf_distribution': stats['mtf_score_distribution'],
            'zone_distribution': stats['zone_score_distribution'],
            'high_confidence_trades': stats['high_confidence_total'],
            'contrarian_trades': stats['contrarian_total'],
            'low_confidence_trades': stats['low_confidence_total']
        }
    })

@app.route('/mfe_mae_stats', methods=['GET'])
def get_mfe_mae_stats():
    """Get MFE/MAE statistics"""
    return jsonify({
        'status': 'success',
        'mfe_mae_stats': best_price_tracker.get_statistics(),
        'optimization_insights': best_price_tracker.get_optimization_insights(),
        'total_tracked_trades': len(best_price_tracker.completed_trades),
        'currently_tracking': len(best_price_tracker.tracked_positions)
    })

@app.route('/mfe_mae_trades', methods=['GET'])
def get_mfe_mae_trades():
    """Get detailed MFE/MAE trade data"""
    limit = request.args.get('limit', 50, type=int)
    offset = request.args.get('offset', 0, type=int)
    
    trades = best_price_tracker.completed_trades
    total = len(trades)
    
    paginated_trades = trades[-(offset+limit):-offset if offset > 0 else None][::-1]
    
    if trades:
        winning_trades = [t for t in trades if t['is_winner']]
        losing_trades = [t for t in trades if not t['is_winner']]
        
        stats_summary = {
            'total_trades': total,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': len(winning_trades) / total if total > 0 else 0,
            'avg_mfe_all': np.mean([t['mfe'] for t in trades]) if trades else 0,
            'avg_mae_all': np.mean([t['mae'] for t in trades]) if trades else 0,
            'avg_mfe_winners': np.mean([t['mfe'] for t in winning_trades]) if winning_trades else 0,
            'avg_mae_winners': np.mean([t['mae'] for t in winning_trades]) if winning_trades else 0,
            'avg_mfe_losers': np.mean([t['mfe'] for t in losing_trades]) if losing_trades else 0,
            'avg_mae_losers': np.mean([t['mae'] for t in losing_trades]) if losing_trades else 0,
            'avg_mfe_efficiency': np.mean([t['mfe_efficiency'] for t in winning_trades]) if winning_trades else 0,
            'avg_gave_back_ratio': np.mean([t['gave_back_ratio'] for t in winning_trades]) if winning_trades else 0
        }
    else:
        stats_summary = {}
    
    return jsonify({
        'status': 'success',
        'trades': paginated_trades,
        'pagination': {
            'total': total,
            'limit': limit,
            'offset': offset,
            'has_more': offset + limit < total
        },
        'summary_stats': stats_summary
    })

@app.route('/mfe_mae_structure/<structure>', methods=['GET'])
def get_mfe_mae_by_structure(structure):
    """Get MFE/MAE statistics for specific structure"""
    structure_trades = [t for t in best_price_tracker.completed_trades 
                       if t['metadata'].get('structure') == structure]
    
    if not structure_trades:
        return jsonify({
            'status': 'error',
            'message': f'No trades found for structure: {structure}'
        }), 404
    
    winning_trades = [t for t in structure_trades if t['is_winner']]
    losing_trades = [t for t in structure_trades if not t['is_winner']]
    
    return jsonify({
        'status': 'success',
        'structure': structure,
        'total_trades': len(structure_trades),
        'winning_trades': len(winning_trades),
        'losing_trades': len(losing_trades),
        'win_rate': len(winning_trades) / len(structure_trades),
        'avg_mfe': np.mean([t['mfe'] for t in structure_trades]),
        'avg_mae': np.mean([t['mae'] for t in structure_trades]),
        'avg_mfe_winners': np.mean([t['mfe'] for t in winning_trades]) if winning_trades else 0,
        'avg_mae_winners': np.mean([t['mae'] for t in winning_trades]) if winning_trades else 0,
        'avg_mfe_losers': np.mean([t['mfe'] for t in losing_trades]) if losing_trades else 0,
        'avg_mae_losers': np.mean([t['mae'] for t in losing_trades]) if losing_trades else 0,
        'recent_trades': structure_trades[-10:]
    })

@app.route('/mfe_mae_apply_insights', methods=['POST'])
def apply_mfe_mae_insights():
    """Apply MFE/MAE insights to trading parameters"""
    try:
        insights = best_price_tracker.get_optimization_insights()
        
        changes_made = []
        
        if insights.get('sl_recommendations'):
            rec = insights['sl_recommendations']
            if rec.get('action') == 'TIGHTEN':
                TRADING_CONFIG['atr_multiplier_sl'] *= 0.9
                changes_made.append(f"SL multiplier: {TRADING_CONFIG['atr_multiplier_sl']:.2f}")
        
        if insights.get('tp_recommendations'):
            rec = insights['tp_recommendations']
            if rec.get('action') == 'WIDEN':
                TRADING_CONFIG['atr_multiplier_tp'] *= 1.2
                changes_made.append(f"TP multiplier: {TRADING_CONFIG['atr_multiplier_tp']:.2f}")
        
        if insights.get('trailing_recommendations'):
            rec = insights['trailing_recommendations']
            if rec.get('action') == 'ENABLE_OR_TIGHTEN':
                TRADING_CONFIG['trailing_start_r'] = max(0.5, TRADING_CONFIG['trailing_start_r'] * 0.9)
                changes_made.append(f"Trailing start: R{TRADING_CONFIG['trailing_start_r']:.2f}")
        
        return jsonify({
            'status': 'success',
            'insights_applied': bool(changes_made),
            'changes_made': changes_made,
            'current_parameters': {
                'atr_multiplier_sl': TRADING_CONFIG['atr_multiplier_sl'],
                'atr_multiplier_tp': TRADING_CONFIG['atr_multiplier_tp'],
                'trailing_start_r': TRADING_CONFIG['trailing_start_r']
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/force_process_queue', methods=['POST'])
def force_process_queue():
    """Force process the learning queue"""
    try:
        with learning_lock:
            items_to_process = list(pending_learning_queue)
            pending_learning_queue.clear()
            
            processed_count = 0
            for item in items_to_process:
                try:
                    ticket = item['result']['ticket']
                    
                    with mt5_lock:
                        positions = mt5.positions_get(ticket=ticket)
                    
                    if not positions:
                        with mt5_lock:
                            deals = mt5.history_deals_get(position=ticket)
                        
                        if deals and len(deals) > 0:
                            exit_deal = None
                            entry_deal = None
                            
                            for deal in deals:
                                if deal.entry == 1:
                                    entry_deal = deal
                                elif deal.entry == 0:
                                    exit_deal = deal
                            
                            if exit_deal and entry_deal:
                                actual_profit = exit_deal.profit
                                exit_price = exit_deal.price
                                entry_price = entry_deal.price
                                
                                # Update symbol-structure performance
                                symbol = item.get('decision', {}).get('symbol')
                                structure = item.get('decision', {}).get('structure_name')
                                
                                if symbol and structure:
                                    update_symbol_structure_performance(symbol, structure, actual_profit)
                                
                                if ticket in best_price_tracker.tracked_positions:
                                    best_price_tracker.finish_tracking(
                                        ticket=ticket,
                                        exit_price=exit_price,
                                        profit=actual_profit,
                                        exit_reason='force_processed'
                                    )
                                
                                trading_memory.add_trade(
                                    trade_data=item['decision'],
                                    market_state=item['market_state'],
                                    parameters_used={
                                        'structure_scores': TRADING_CONFIG['structure_scores'].copy(),
                                        'mtf_weights': TRADING_CONFIG['mtf_scoring']['weights'].copy(),
                                        'confidence': item['decision'].get('final_confidence', 'MEDIUM'),
                                        'risk_amount': TRADING_CONFIG['risk_percent'],
                                        'trailing_used': TRADING_CONFIG['use_trailing_stops'],
                                        'partial_exits': TRADING_CONFIG['use_partial_profits']
                                    },
                                    result={
                                        'profit': actual_profit,
                                        'success': actual_profit > 0,
                                        'timestamp': item['result']['timestamp'],
                                        'exit_price': exit_price,
                                        'entry_price': entry_price
                                    }
                                )
                                processed_count += 1
                except Exception as e:
                    logging.error(f"Error force processing ticket {item['result'].get('ticket', 'unknown')}: {e}")
            
            trading_memory.save_memory()
            
            return jsonify({
                'status': 'success',
                'message': f'Force processed {processed_count} items from queue',
                'processed': processed_count,
                'remaining': len(pending_learning_queue)
            })
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ===== PER-SYMBOL API ENDPOINTS =====

@app.route('/symbol_stats', methods=['GET'])
def get_all_symbol_stats():
    """Get stats for all symbols"""
    stats_by_symbol = {}
    
    for symbol, config in SYMBOL_CONFIGS.items():
        symbol_trades = [t for t in trading_memory.trades 
                        if t['trade_data'].get('symbol') == symbol]
        
        # Get structure performance for this symbol
        structure_perf = get_symbol_structure_performance(symbol)
        
        stats_by_symbol[symbol] = {
            'trades_count': config['trades_count'],
            'wins': config['wins'],
            'losses': config['losses'],
            'win_rate': config['win_rate'],
            'total_profit': config['total_profit'],
            'risk_multiplier': config['risk_multiplier'],
            'structure_scores': config['structure_scores'],
            'mtf_weights': config['mtf_weights'],
            'contrarian_rules': config['contrarian_rules'],
            'atr_multiplier_sl': config['atr_multiplier_sl'],
            'atr_multiplier_tp': config['atr_multiplier_tp'],
            'last_optimized': config['last_optimized'],
            'recent_trades': len([t for t in symbol_trades[-50:]]),
            'structure_performance': {
                'best_structures': structure_perf.get('best_structures', []),
                'worst_structures': structure_perf.get('worst_structures', []),
                'total_trades': structure_perf.get('total_trades', 0),
                'structures_with_data': sum(1 for struct in ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                                                           'order_block', 'equal_hl', 'fvg'] 
                                          if structure_perf[struct]['trades'] > 0)
            }
        }
    
    return jsonify({
        'status': 'success',
        'symbols': stats_by_symbol,
        'total_symbols': len(SYMBOL_CONFIGS)
    })

@app.route('/symbol_stats/<symbol>', methods=['GET'])
def get_single_symbol_stats(symbol):
    """Get detailed stats for one symbol"""
    if symbol not in SYMBOL_CONFIGS:
        return jsonify({'error': f'Symbol {symbol} not found'}), 404
    
    config = get_symbol_config(symbol)
    symbol_trades = [t for t in trading_memory.trades 
                    if t['trade_data'].get('symbol') == symbol]
    
    # Calculate additional stats
    winning_trades = [t for t in symbol_trades if t['result'].get('profit', 0) > 0]
    losing_trades = [t for t in symbol_trades if t['result'].get('profit', 0) < 0]
    
    avg_win = np.mean([t['result']['profit'] for t in winning_trades]) if winning_trades else 0
    avg_loss = np.mean([t['result']['profit'] for t in losing_trades]) if losing_trades else 0
    
    # Get structure performance
    structure_perf = get_symbol_structure_performance(symbol)
    
    # Get structure performance details
    structure_performance_details = []
    for struct in ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                   'order_block', 'equal_hl', 'fvg']:
        perf = structure_perf[struct]
        if perf['trades'] > 0:
            structure_performance_details.append({
                'structure': struct,
                'trades': perf['trades'],
                'wins': perf['wins'],
                'win_rate': perf['win_rate'],
                'total_profit': perf['total_profit'],
                'avg_profit': perf['total_profit'] / perf['trades'],
                'is_best': struct in structure_perf.get('best_structures', []),
                'is_worst': struct in structure_perf.get('worst_structures', [])
            })
    
    # Sort by win rate
    structure_performance_details.sort(key=lambda x: x['win_rate'], reverse=True)
    
    mfe_symbol_trades = [t for t in best_price_tracker.completed_trades 
                        if t.get('metadata', {}).get('symbol') == symbol]
    
    mfe_stats = {}
    if mfe_symbol_trades:
        winning_mfe = [t for t in mfe_symbol_trades if t['is_winner']]
        losing_mfe = [t for t in mfe_symbol_trades if not t['is_winner']]
        
        if winning_mfe:
            mfe_stats['avg_mfe_winners'] = np.mean([t['mfe'] for t in winning_mfe])
            mfe_stats['avg_mae_winners'] = np.mean([t['mae'] for t in winning_mfe])
            mfe_stats['avg_mfe_efficiency'] = np.mean([t['mfe_efficiency'] for t in winning_mfe])
        
        if losing_mfe:
            mfe_stats['avg_mfe_losers'] = np.mean([t['mfe'] for t in losing_mfe])
            mfe_stats['avg_mae_losers'] = np.mean([t['mae'] for t in losing_mfe])
    
    return jsonify({
        'status': 'success',
        'symbol': symbol,
        'overview': {
            'total_trades': len(symbol_trades),
            'wins': len(winning_trades),
            'losses': len(losing_trades),
            'win_rate': config['win_rate'],
            'total_profit': config['total_profit'],
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': abs(sum([t['result']['profit'] for t in winning_trades]) / 
                                sum([t['result']['profit'] for t in losing_trades])) 
                                if losing_trades else 0,
            'mfe_stats': mfe_stats
        },
        'parameters': {
            'structure_scores': config['structure_scores'],
            'mtf_weights': config['mtf_weights'],
            'contrarian_rules': config['contrarian_rules'],
            'risk_multiplier': config['risk_multiplier'],
            'atr_multiplier_sl': config['atr_multiplier_sl'],
            'atr_multiplier_tp': config['atr_multiplier_tp'],
            'trailing_start_r': config['trailing_start_r'],
            'trailing_distance_atr': config['trailing_distance_atr']
        },
        'structure_performance': {
            'best_structures': structure_perf.get('best_structures', []),
            'worst_structures': structure_perf.get('worst_structures', []),
            'details': structure_performance_details,
            'total_trades': structure_perf.get('total_trades', 0),
            'last_updated': structure_perf.get('last_updated')
        },
        'last_optimized': config['last_optimized'],
        'recent_trades': symbol_trades[-20:],
        'mfe_trades': mfe_symbol_trades[-10:] if mfe_symbol_trades else []
    })

@app.route('/compare_symbols', methods=['GET'])
def compare_symbols():
    """Compare performance across symbols"""
    comparison = []
    
    for symbol, config in SYMBOL_CONFIGS.items():
        if config['trades_count'] < 10:
            continue
        
        # Calculate Sharpe ratio for symbol
        symbol_trades = [t for t in trading_memory.trades 
                        if t['trade_data'].get('symbol') == symbol]
        
        profits = [t['result'].get('profit', 0) for t in symbol_trades]
        
        if len(profits) >= 10:
            returns = np.array(profits)
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        else:
            sharpe = 0
        
        # Get structure performance
        structure_perf = get_symbol_structure_performance(symbol)
        best_structure = structure_perf.get('best_structures', [])[0] if structure_perf.get('best_structures') else None
        
        comparison.append({
            'symbol': symbol,
            'trades': config['trades_count'],
            'win_rate': config['win_rate'],
            'total_profit': config['total_profit'],
            'sharpe_ratio': sharpe,
            'risk_multiplier': config['risk_multiplier'],
            'best_structure': best_structure,
            'best_structure_win_rate': structure_perf.get(best_structure, {}).get('win_rate', 0) if best_structure else 0,
            'best_structure_trades': structure_perf.get(best_structure, {}).get('trades', 0) if best_structure else 0,
            'performance_grade': calculate_performance_grade(config)
        })
    
    # Sort by win rate
    comparison.sort(key=lambda x: x['win_rate'], reverse=True)
    
    return jsonify({
        'status': 'success',
        'symbols': comparison,
        'best_performer': comparison[0] if comparison else None,
        'worst_performer': comparison[-1] if comparison else None
    })

def calculate_performance_grade(config):
    """Calculate performance grade for symbol"""
    win_rate = config['win_rate']
    trades = config['trades_count']
    
    if trades < 20:
        return 'I'
    
    if win_rate >= 0.60:
        return 'A'
    elif win_rate >= 0.55:
        return 'B'
    elif win_rate >= 0.50:
        return 'C'
    elif win_rate >= 0.45:
        return 'D'
    else:
        return 'F'

@app.route('/reset_symbol_config/<symbol>', methods=['POST'])
def reset_symbol_config(symbol):
    """Reset a symbol's configuration to defaults"""
    if symbol in SYMBOL_CONFIGS:
        SYMBOL_CONFIGS.pop(symbol)
    
    # This will create fresh config with defaults
    get_symbol_config(symbol)
    
    trading_memory.save_memory()
    
    return jsonify({
        'status': 'success',
        'message': f'Reset {symbol} configuration to defaults'
    })

@app.route('/export_symbol_configs', methods=['GET'])
def export_symbol_configs():
    """Export all symbol configs to JSON file"""
    try:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'symbol_configs_{timestamp}.json'
        
        export_data = {
            'exported_at': datetime.now().isoformat(),
            'symbol_configs': SYMBOL_CONFIGS,
            'symbol_structure_performance': symbol_structure_performance,
            'global_config': {
                'structure_scores': TRADING_CONFIG['structure_scores'],
                'mtf_weights': TRADING_CONFIG['mtf_scoring']['weights'],
                'contrarian_rules': TRADING_CONFIG['contrarian_trading']['rules'],
                'risk_by_confidence': TRADING_CONFIG['risk_by_confidence']
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        return jsonify({
            'status': 'success',
            'message': f'Exported {len(SYMBOL_CONFIGS)} symbol configs to {filename}',
            'filename': filename
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ===== SYMBOL STRUCTURE PERFORMANCE ENDPOINTS =====

@app.route('/symbol_structure_performance', methods=['GET'])
def get_symbol_structure_performance_endpoint():
    """Get structure performance for all symbols"""
    # Create a summary for each symbol
    symbol_summaries = {}
    
    for symbol, perf in symbol_structure_performance.items():
        # Count structures with data
        structures_with_data = sum(1 for struct in ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                                                   'order_block', 'equal_hl', 'fvg'] 
                                 if perf[struct]['trades'] > 0)
        
        # Calculate overall win rate
        total_wins = sum(perf[struct]['wins'] for struct in ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                                                            'order_block', 'equal_hl', 'fvg'])
        total_trades = sum(perf[struct]['trades'] for struct in ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                                                                'order_block', 'equal_hl', 'fvg'])
        
        symbol_summaries[symbol] = {
            'structures_with_data': structures_with_data,
            'total_trades': total_trades,
            'total_wins': total_wins,
            'overall_win_rate': total_wins / total_trades if total_trades > 0 else 0,
            'best_structures': perf.get('best_structures', []),
            'worst_structures': perf.get('worst_structures', []),
            'last_updated': perf.get('last_updated')
        }
    
    return jsonify({
        'status': 'success',
        'symbol_structure_performance': symbol_summaries,
        'total_symbols_tracked': len(symbol_structure_performance)
    })

@app.route('/symbol_structure_performance/<symbol>', methods=['GET'])
def get_single_symbol_structure_performance(symbol):
    """Get structure performance for a specific symbol"""
    if symbol not in symbol_structure_performance:
        return jsonify({'error': f'Symbol {symbol} not tracked'}), 404
    
    perf = symbol_structure_performance[symbol]
    
    # Calculate summary
    structures = ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                  'order_block', 'equal_hl', 'fvg']
    
    performance_summary = []
    for struct in structures:
        if perf[struct]['trades'] > 0:
            performance_summary.append({
                'structure': struct,
                'trades': perf[struct]['trades'],
                'wins': perf[struct]['wins'],
                'win_rate': perf[struct]['win_rate'],
                'total_profit': perf[struct]['total_profit'],
                'avg_profit': perf[struct]['total_profit'] / perf[struct]['trades'],
                'is_best': struct in perf.get('best_structures', []),
                'is_worst': struct in perf.get('worst_structures', [])
            })
    
    # Sort by win rate
    performance_summary.sort(key=lambda x: x['win_rate'], reverse=True)
    
    return jsonify({
        'status': 'success',
        'symbol': symbol,
        'performance_summary': performance_summary,
        'best_structures': perf.get('best_structures', []),
        'worst_structures': perf.get('worst_structures', []),
        'total_trades': perf['total_trades'],
        'last_updated': perf['last_updated']
    })

@app.route('/force_update_best_structures', methods=['POST'])
def force_update_best_structures():
    """Manually trigger best structure identification"""
    data = request.get_json() or {}
    
    if 'symbol' in data:
        symbols = [data['symbol']]
    else:
        symbols = list(symbol_structure_performance.keys())
    
    updated = []
    for symbol in symbols:
        update_best_structures_for_symbol(symbol)
        updated.append(symbol)
    
    return jsonify({
        'success': True,
        'message': f'Updated best structures for {len(updated)} symbols',
        'updated_symbols': updated
    })

@app.route('/get_structure_recommendations/<symbol>', methods=['GET'])
def get_structure_recommendations(symbol):
    """Get trading recommendations for a symbol based on structure performance"""
    if symbol not in symbol_structure_performance:
        return jsonify({'error': f'Symbol {symbol} not tracked'}), 404
    
    perf = get_symbol_structure_performance(symbol)
    
    recommendations = {
        'symbol': symbol,
        'recommendations': [],
        'warnings': []
    }
    
    # Check each structure
    for struct in ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                   'order_block', 'equal_hl', 'fvg']:
        struct_perf = perf[struct]
        
        if struct_perf['trades'] >= 10:
            win_rate = struct_perf['win_rate']
            
            if win_rate >= 0.6:
                recommendations['recommendations'].append({
                    'structure': struct,
                    'action': 'INCREASE_FOCUS',
                    'reason': f'High win rate: {win_rate:.1%}',
                    'trades': struct_perf['trades']
                })
            elif win_rate <= 0.4:
                recommendations['warnings'].append({
                    'structure': struct,
                    'action': 'REDUCE_OR_AVOID',
                    'reason': f'Low win rate: {win_rate:.1%}',
                    'trades': struct_perf['trades']
                })
    
    # Check if symbol has best structures identified
    if perf.get('best_structures'):
        recommendations['best_structures'] = {
            'structures': perf['best_structures'],
            'recommendation': 'Focus trading on these structures',
            'note': 'These structures have shown the best performance for this symbol'
        }
    
    if perf.get('worst_structures'):
        recommendations['worst_structures'] = {
            'structures': perf['worst_structures'],
            'recommendation': 'Avoid or reduce trading on these structures',
            'note': 'These structures have shown the worst performance for this symbol'
        }
    
    return jsonify({
        'status': 'success',
        'recommendations': recommendations
    })

# ===== AUTO-MANAGEMENT CONTROL ENDPOINTS =====

@app.route('/auto_management_stats', methods=['GET'])
def auto_management_stats():
    """Get auto-management statistics"""
    protected_symbols = auto_manager.get_symbols_with_trade_history()
    
    return jsonify({
        'status': 'success',
        'auto_management': {
            'enabled': True,
            'min_trades_for_decisions': auto_manager.min_trades_for_decisions,
            'structure_disable_threshold': auto_manager.structure_disable_threshold,
            'symbol_remove_threshold': auto_manager.symbol_remove_threshold,
            'symbol_reduce_threshold': auto_manager.symbol_reduce_threshold,
            'structure_enable_threshold': auto_manager.structure_enable_threshold,
            'structure_disable_threshold': auto_manager.structure_disable_threshold,
            'min_trades_for_structure_decision': auto_manager.min_trades_for_structure_decision,
            'last_optimization': auto_manager.last_optimization.isoformat() if hasattr(auto_manager.last_optimization, 'isoformat') else str(auto_manager.last_optimization),
            'changes_made': auto_manager.changes_made[-10:] if auto_manager.changes_made else [],
            'protection_active': True,
            'protected_symbols_count': len(protected_symbols),
            'protection_note': 'Symbols with trade history are PROTECTED from auto-removal',
            'parameter_updates_enabled': True,
            'parameter_update_method': 'apply_learned_parameters()',
            'structure_auto_management': True,
            'structure_optimization': 'Identifies best/worst structures per symbol'
        },
        'symbol_recommendations': {
            'to_consider_removing': [],
            'to_reduce_risk': []
        }
    })

@app.route('/force_parameter_update', methods=['POST'])
def force_parameter_update():
    """Manually trigger parameter update from learned values"""
    try:
        changes = auto_manager.apply_learned_parameters()
        
        return jsonify({
            'success': True,
            'message': f'Applied {len(changes)} parameter updates',
            'changes': changes,
            'current_parameters': {
                'structure_scores': TRADING_CONFIG['structure_scores'],
                'mtf_weights': TRADING_CONFIG['mtf_scoring']['weights'],
                'confidence_thresholds': TRADING_CONFIG['mtf_scoring']['confidence_thresholds'],
                'risk_by_confidence': TRADING_CONFIG['risk_by_confidence'],
                'contrarian_rules': TRADING_CONFIG['contrarian_trading']['rules']
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/force_auto_manage', methods=['POST'])
def force_auto_manage():
    """Manually trigger auto-management"""
    try:
        auto_manager.auto_manage()
        
        # Get current recommendations
        protected_symbols = auto_manager.get_symbols_with_trade_history()
        recommendations = {
            'symbols_to_consider_removing': [],
            'symbols_to_reduce_risk': []
        }
        
        for symbol, config in SYMBOL_CONFIGS.items():
            if config['trades_count'] >= 100:
                win_rate = config.get('win_rate', 0)
                
                if win_rate < auto_manager.symbol_remove_threshold:
                    recommendations['symbols_to_consider_removing'].append({
                        'symbol': symbol,
                        'win_rate': win_rate,
                        'trades': config['trades_count'],
                        'protected': symbol in protected_symbols
                    })
                    
                elif win_rate < auto_manager.symbol_reduce_threshold:
                    recommendations['symbols_to_reduce_risk'].append({
                        'symbol': symbol,
                        'win_rate': win_rate,
                        'current_risk': config.get('risk_multiplier', 1.0),
                        'protected': symbol in protected_symbols
                    })
        
        return jsonify({
            'success': True,
            'message': f'Auto-management completed with {len(auto_manager.changes_made)} changes',
            'changes_made': auto_manager.changes_made,
            'recommendations': recommendations,
            'symbol_configs_count': len(SYMBOL_CONFIGS),
            'protected_symbols_count': len(protected_symbols),
            'symbol_structure_tracking': {
                'total_symbols': len(symbol_structure_performance),
                'symbols_with_best_structures': sum(1 for perf in symbol_structure_performance.values() 
                                                   if len(perf.get('best_structures', [])) > 0)
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/update_auto_management_settings', methods=['POST'])
def update_auto_management_settings():
    """Update auto-management thresholds"""
    try:
        data = request.get_json() or {}
        
        if 'min_trades_for_decisions' in data:
            auto_manager.min_trades_for_decisions = int(data['min_trades_for_decisions'])
        
        if 'structure_disable_threshold' in data:
            auto_manager.structure_disable_threshold = float(data['structure_disable_threshold'])
        
        if 'symbol_remove_threshold' in data:
            auto_manager.symbol_remove_threshold = float(data['symbol_remove_threshold'])
        
        if 'symbol_reduce_threshold' in data:
            auto_manager.symbol_reduce_threshold = float(data['symbol_reduce_threshold'])
        
        # Structure auto-management settings
        if 'structure_enable_threshold' in data:
            auto_manager.structure_enable_threshold = float(data['structure_enable_threshold'])
        
        if 'structure_disable_threshold' in data:
            auto_manager.structure_disable_threshold = float(data['structure_disable_threshold'])
        
        if 'min_trades_for_structure_decision' in data:
            auto_manager.min_trades_for_structure_decision = int(data['min_trades_for_structure_decision'])
        
        return jsonify({
            'success': True,
            'message': 'Auto-management settings updated',
            'settings': {
                'min_trades_for_decisions': auto_manager.min_trades_for_decisions,
                'structure_disable_threshold': auto_manager.structure_disable_threshold,
                'symbol_remove_threshold': auto_manager.symbol_remove_threshold,
                'symbol_reduce_threshold': auto_manager.symbol_reduce_threshold,
                'structure_enable_threshold': auto_manager.structure_enable_threshold,
                'structure_disable_threshold': auto_manager.structure_disable_threshold,
                'min_trades_for_structure_decision': auto_manager.min_trades_for_structure_decision
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/automation_summary', methods=['GET'])
def automation_summary():
    """Get summary of automation capabilities"""
    protected_symbols = auto_manager.get_symbols_with_trade_history()
    
    # Count symbols with best structures identified
    symbols_with_best_structures = sum(1 for perf in symbol_structure_performance.values() 
                                      if len(perf.get('best_structures', [])) > 0)
    
    return jsonify({
        'status': 'success',
        'summary': 'The bot AUTOMATICALLY:',
        'automations': [
            '✅ Identifies BEST structures for each symbol',
            '✅ Identifies WORST structures for each symbol',
            '✅ Boosts scores for best structures',
            '✅ Reduces scores for worst structures',
            '✅ Focuses trading on what works per symbol',
            '✅ Optimizes parameters (scores, weights, rules)',
            '✅ Applies learned parameters to global config',
            '✅ Adjusts risk multipliers based on performance',
            '✅ Updates ATR multipliers based on MFE/MAE',
            '✅ Uses ML for better SL/TP predictions',
            '✅ Applies all optimized parameters immediately',
            '✅ Auto-disables structures with scores < 15',
            '✅ Auto-logs recommendations for poor symbols',
            '✅ Auto-cleans unused symbol configs',
            '🛡️ PROTECTS symbols with trade history from removal',
            '🛡️ Never removes symbols that have been traded',
            '🔄 Parameter updates now work: auto_manager.apply_learned_parameters()'
        ],
        'manual_review_needed': [
            '⚠️ Review symbols with < 45% win rate',
            '⚠️ Review /compare_symbols report monthly',
            '⚠️ Adjust symbol list based on performance',
            '⚠️ Monitor /symbol_structure_performance for insights'
        ],
        'protection_status': {
            'active': True,
            'protected_symbols_count': len(protected_symbols),
            'protection_note': 'Symbols with trade history are PROTECTED and will NEVER be auto-removed'
        },
        'structure_optimization': {
            'enabled': True,
            'symbols_tracked': len(symbol_structure_performance),
            'symbols_with_best_structures': symbols_with_best_structures,
            'optimization_method': 'Identifies winning systems per symbol',
            'note': 'Each symbol develops its own "personality" for what structures work'
        },
        'parameter_updates': {
            'enabled': True,
            'method': 'apply_learned_parameters()',
            'last_applied': auto_manager.last_optimization.isoformat(),
            'note': 'Now updates TRADING_CONFIG from learned SYMBOL_CONFIGS'
        },
        'note': 'The bot now identifies WHICH structures work best for EACH symbol and focuses trading accordingly!'
    })

# ===== RECOVERY ENDPOINTS =====

@app.route('/audit_stock_data', methods=['GET'])
def audit_stock_data():
    """Audit all stock trade data in memory"""
    
    stocks_to_check = ['AAPLm', 'MSFTm', 'NVDAm', 'TSLAm', 'GBPJPYm']
    results = {}
    
    for symbol in stocks_to_check:
        # Get all trades for this symbol
        symbol_trades = [
            t for t in trading_memory.trades
            if t['trade_data'].get('symbol') == symbol
        ]
        
        if symbol_trades:
            # Analyze trade data
            profits = [t['result'].get('profit', 0) for t in symbol_trades]
            winning_trades = [p for p in profits if p > 0]
            losing_trades = [p for p in profits if p < 0]
            
            # Get trade timestamps
            timestamps = [t['timestamp'] for t in symbol_trades]
            timestamps.sort()
            
            # Find structures used
            structures_used = []
            for trade in symbol_trades:
                struct = trade['trade_data'].get('structure_name')
                if struct and struct not in structures_used:
                    structures_used.append(struct)
            
            # Get structure performance for this symbol
            structure_perf = get_symbol_structure_performance(symbol)
            
            results[symbol] = {
                'total_trades': len(symbol_trades),
                'winning_trades': len(winning_trades),
                'losing_trades': len(losing_trades),
                'win_rate': len(winning_trades) / len(symbol_trades) if symbol_trades else 0,
                'total_profit': sum(profits),
                'avg_profit': np.mean(profits) if profits else 0,
                'first_trade': timestamps[0] if timestamps else None,
                'last_trade': timestamps[-1] if timestamps else None,
                'structures_used': structures_used,
                'in_mfe_data': len([t for t in best_price_tracker.completed_trades 
                                   if t.get('metadata', {}).get('symbol') == symbol]),
                'currently_in_config': symbol in SYMBOL_CONFIGS,
                'in_symbol_map': symbol in TRADING_CONFIG['symbol_map'].values(),
                'structure_performance': {
                    'best_structures': structure_perf.get('best_structures', []),
                    'worst_structures': structure_perf.get('worst_structures', []),
                    'structures_with_data': sum(1 for struct in ['internal_bos', 'internal_choch', 'swing_bos', 'swing_choch', 
                                                               'order_block', 'equal_hl', 'fvg'] 
                                              if structure_perf[struct]['trades'] > 0)
                }
            }
        else:
            results[symbol] = {
                'total_trades': 0,
                'note': 'No trade data found in memory'
            }
    
    # Summary
    total_stock_trades = sum([r['total_trades'] for r in results.values()])
    
    return jsonify({
        'audit_results': results,
        'summary': {
            'total_stock_trades_in_memory': total_stock_trades,
            'symbols_with_data': [s for s, r in results.items() if r['total_trades'] > 0],
            'symbols_without_data': [s for s, r in results.items() if r['total_trades'] == 0],
            'symbols_with_structure_performance': [s for s, r in results.items() 
                                                  if r.get('structure_performance', {}).get('structures_with_data', 0) > 0]
        }
    })

@app.route('/full_recover_stocks', methods=['POST'])
def full_recover_stocks():
    """Complete recovery of stocks with all learned parameters"""
    
    stocks = [
        ('AAPL', 'AAPLm'),
        ('MSFT', 'MSFTm'),
        ('NVDA', 'NVDAm'),
        ('TSLA', 'TSLAm'),
        ('GBPJPY', 'GBPJPYm')
    ]
    
    recovered_symbols = []
    recovery_details = []
    
    for tv_symbol, mt5_symbol in stocks:
        # 1. Add to symbol_map
        TRADING_CONFIG['symbol_map'][tv_symbol] = mt5_symbol
        
        # 2. Get or create config
        config = get_symbol_config(mt5_symbol)
        
        # 3. Find all trades for this symbol
        symbol_trades = [
            t for t in trading_memory.trades
            if t['trade_data'].get('symbol') == mt5_symbol
        ]
        
        if not symbol_trades:
            recovery_details.append({
                'symbol': mt5_symbol,
                'status': 'NO_DATA',
                'message': 'No trade data found in memory'
            })
            continue
        
        # 4. Calculate statistics
        profits = [t['result'].get('profit', 0) for t in symbol_trades]
        winning_trades = [p for p in profits if p > 0]
        losing_trades = [p for p in profits if p < 0]
        
        # 5. Update config with REAL data
        config['trades_count'] = len(symbol_trades)
        config['wins'] = len(winning_trades)
        config['losses'] = len(losing_trades)
        config['win_rate'] = len(winning_trades) / len(symbol_trades) if symbol_trades else 0
        config['total_profit'] = sum(profits)
        
        # 6. Update symbol structure performance from historical trades
        for trade in symbol_trades:
            structure = trade['trade_data'].get('structure_name')
            profit = trade['result'].get('profit', 0)
            
            if structure:
                update_symbol_structure_performance(mt5_symbol, structure, profit)
        
        # 7. LEARN from historical trades (re-optimize)
        logging.info(f"🧠 Re-learning from {len(symbol_trades)} historical trades for {mt5_symbol}...")
        
        # Group trades by structure for learning
        structure_performance = {}
        for trade in symbol_trades:
            structure = trade['trade_data'].get('structure_name')
            profit = trade['result'].get('profit', 0)
            
            if structure:
                if structure not in structure_performance:
                    structure_performance[structure] = {'profits': [], 'count': 0}
                structure_performance[structure]['profits'].append(profit)
                structure_performance[structure]['count'] += 1
        
        # Update structure scores based on historical performance
        for structure, perf in structure_performance.items():
            if perf['count'] >= 3:  # Minimum samples
                avg_profit = np.mean(perf['profits'])
                
                # Adjust structure score based on historical profitability
                base_score = config['structure_scores'].get(structure, 25)
                
                if avg_profit > 0:
                    # Increase score for profitable structures
                    adjustment = min(10, avg_profit * 0.1)
                    config['structure_scores'][structure] = min(50, base_score + adjustment)
                else:
                    # Decrease score for losing structures
                    adjustment = max(-10, avg_profit * 0.1)
                    config['structure_scores'][structure] = max(5, base_score + adjustment)
        
        # 8. Analyze MTF alignment from historical trades
        mtf_performance = {'m15': [], 'h1': [], 'h4': []}
        for trade in symbol_trades:
            mtf_score = trade['trade_data'].get('mtf_score', 0)
            profit = trade['result'].get('profit', 0)
            
            if 'mtf_details' in trade['trade_data']:
                mtf_details = trade['trade_data']['mtf_details']
                for tf in ['m15', 'h1', 'h4']:
                    if tf in mtf_details.get('details', {}):
                        mtf_performance[tf].append(profit)
        
        # Adjust MTF weights based on historical performance
        for tf in mtf_performance:
            if len(mtf_performance[tf]) >= 5:
                avg_profit = np.mean(mtf_performance[tf])
                if avg_profit > 0:
                    # Increase weight for profitable timeframes
                    config['mtf_weights'][tf] = min(70, config['mtf_weights'][tf] + 5)
                else:
                    # Decrease weight for unprofitable timeframes
                    config['mtf_weights'][tf] = max(10, config['mtf_weights'][tf] - 5)
        
        # Normalize MTF weights
        total_weights = sum(config['mtf_weights'].values())
        if total_weights > 0:
            for tf in config['mtf_weights']:
                config['mtf_weights'][tf] = (config['mtf_weights'][tf] / total_weights) * 100
        
        # 9. Update contrarian rules based on historical confidence performance
        confidence_performance = {}
        for trade in symbol_trades:
            confidence = trade['trade_data'].get('final_confidence', 'MEDIUM')
            trade_type = trade['trade_data'].get('trade_type', 'DIRECTIONAL')
            profit = trade['result'].get('profit', 0)
            
            key = (confidence, trade_type)
            if key not in confidence_performance:
                confidence_performance[key] = {'profits': [], 'count': 0}
            confidence_performance[key]['profits'].append(profit)
            confidence_performance[key]['count'] += 1
        
        # Optimize contrarian rules
        for confidence in ['VERY_HIGH', 'HIGH', 'MEDIUM', 'LOW', 'VERY_LOW']:
            directional_key = (confidence, 'DIRECTIONAL')
            contrarian_key = (confidence, 'CONTRARIAN')
            
            dir_avg = 0
            con_avg = 0
            dir_count = 0
            con_count = 0
            
            if directional_key in confidence_performance and confidence_performance[directional_key]['count'] >= 3:
                dir_avg = np.mean(confidence_performance[directional_key]['profits'])
                dir_count = confidence_performance[directional_key]['count']
            
            if contrarian_key in confidence_performance and confidence_performance[contrarian_key]['count'] >= 3:
                con_avg = np.mean(confidence_performance[contrarian_key]['profits'])
                con_count = confidence_performance[contrarian_key]['count']
            
            # Update rule based on historical performance
            if con_count >= 3 and dir_count >= 3:
                if con_avg > dir_avg * 1.2 and con_avg > 0:
                    config['contrarian_rules'][confidence] = 'CONTRARIAN'
                elif dir_avg > con_avg * 1.2 and dir_avg > 0:
                    config['contrarian_rules'][confidence] = 'DIRECTIONAL'
        
        # 10. Update best structures for the symbol
        update_best_structures_for_symbol(mt5_symbol)
        
        # 11. Set last optimized timestamp
        config['last_optimized'] = datetime.now().isoformat()
        
        # 12. Log recovery
        recovered_symbols.append(mt5_symbol)
        recovery_details.append({
            'symbol': mt5_symbol,
            'status': 'RECOVERED',
            'trades': len(symbol_trades),
            'win_rate': config['win_rate'],
            'total_profit': config['total_profit'],
            'structures_learned': list(structure_performance.keys()),
            'best_structures': get_symbol_structure_performance(mt5_symbol).get('best_structures', []),
            'worst_structures': get_symbol_structure_performance(mt5_symbol).get('worst_structures', []),
            'mtf_weights': config['mtf_weights'],
            'contrarian_rules': config['contrarian_rules']
        })
        
        logging.info(f"✅ Fully recovered {mt5_symbol} with {len(symbol_trades)} trades, win rate: {config['win_rate']:.1%}")
        logging.info(f"   Best structures: {get_symbol_structure_performance(mt5_symbol).get('best_structures', [])}")
        logging.info(f"   Worst structures: {get_symbol_structure_performance(mt5_symbol).get('worst_structures', [])}")
    
    # Apply the recovered parameters to global config
    auto_manager.apply_learned_parameters()
    
    # Save everything
    trading_memory.save_memory()
    
    return jsonify({
        'status': 'COMPLETE_RECOVERY',
        'recovered_symbols': recovered_symbols,
        'details': recovery_details,
        'symbol_map_updated': True,
        'parameters_applied': True,
        'structure_performance_updated': True,
        'total_symbols_now': len(SYMBOL_CONFIGS),
        'next_steps': [
            "Stocks are now back in trading rotation",
            "Historical data used to optimize parameters",
            "Structure performance tracked and optimized",
            "Best/worst structures identified per symbol",
            "Optimized parameters applied to global config",
            "Auto-management will not remove them again (with PROTECTION)",
            "Symbols are now PROTECTED from future auto-removal"
        ]
    })

@app.route('/verify_recovery', methods=['GET'])
def verify_recovery():
    """Verify stock recovery status"""
    
    stocks = ['AAPLm', 'MSFTm', 'NVDAm', 'TSLAm', 'GBPJPYm']
    verification = {}
    
    for symbol in stocks:
        # Check all places
        in_symbol_map = symbol in TRADING_CONFIG['symbol_map'].values()
        in_configs = symbol in SYMBOL_CONFIGS
        config = SYMBOL_CONFIGS.get(symbol, {})
        
        # Find TV symbol that maps to this MT5 symbol
        tv_symbol = None
        for tv, mt5 in TRADING_CONFIG['symbol_map'].items():
            if mt5 == symbol:
                tv_symbol = tv
                break
        
        # Check structure performance
        structure_perf = get_symbol_structure_performance(symbol)
        
        verification[symbol] = {
            'in_symbol_map': in_symbol_map,
            'tv_symbol': tv_symbol,
            'in_configs': in_configs,
            'trades_count': config.get('trades_count', 0),
            'win_rate': config.get('win_rate', 0),
            'last_optimized': config.get('last_optimized'),
            'structure_performance': {
                'has_data': structure_perf['total_trades'] > 0,
                'best_structures': structure_perf.get('best_structures', []),
                'worst_structures': structure_perf.get('worst_structures', []),
                'total_trades': structure_perf.get('total_trades', 0)
            },
            'protected': True  # Will be protected from future removal
        }
    
    return jsonify({
        'verification': verification,
        'all_protected': all(v['in_symbol_map'] and v['in_configs'] for v in verification.values()),
        'recommendation': 'All stocks should show in_symbol_map=true and in_configs=true'
    })

# ===== CONTROL ENDPOINTS =====

@app.route('/toggle_contrarian', methods=['POST'])
def toggle_contrarian():
    """Enable/disable contrarian trading"""
    data = request.get_json()
    if data and 'enabled' in data:
        TRADING_CONFIG['contrarian_trading']['enabled'] = bool(data['enabled'])
        logging.info(f"Contrarian trading {'ENABLED' if TRADING_CONFIG['contrarian_trading']['enabled'] else 'DISABLED'}")
        return jsonify({
            'success': True, 
            'contrarian_enabled': TRADING_CONFIG['contrarian_trading']['enabled']
        })
    return jsonify({'error': 'Missing enabled parameter'}), 400

@app.route('/toggle_learning', methods=['POST'])
def toggle_learning():
    """Enable/disable self-learning"""
    data = request.get_json()
    if data and 'enabled' in data:
        TRADING_CONFIG['self_learning']['enabled'] = bool(data['enabled'])
        logging.info(f"Self-learning {'ENABLED' if TRADING_CONFIG['self_learning']['enabled'] else 'DISABLED'}")
        return jsonify({
            'success': True, 
            'learning_enabled': TRADING_CONFIG['self_learning']['enabled']
        })
    return jsonify({'error': 'Missing enabled parameter'}), 400

@app.route('/toggle_ml', methods=['POST'])
def toggle_ml():
    """Enable/disable ML predictions"""
    data = request.get_json()
    if data and 'enabled' in data:
        ML_CONFIG['enabled'] = bool(data['enabled'])
        TRADING_CONFIG['use_ml_predictions'] = bool(data['enabled'])
        logging.info(f"ML predictions {'ENABLED' if ML_CONFIG['enabled'] else 'DISABLED'}")
        return jsonify({
            'success': True, 
            'ml_enabled': ML_CONFIG['enabled']
        })
    return jsonify({'error': 'Missing enabled parameter'}), 400

@app.route('/toggle_trailing', methods=['POST'])
def toggle_trailing():
    """Enable/disable trailing stops"""
    data = request.get_json()
    if data and 'enabled' in data:
        TRADING_CONFIG['use_trailing_stops'] = bool(data['enabled'])
        logging.info(f"Trailing stops {'ENABLED' if TRADING_CONFIG['use_trailing_stops'] else 'DISABLED'}")
        return jsonify({
            'success': True, 
            'trailing_enabled': TRADING_CONFIG['use_trailing_stops']
        })
    return jsonify({'error': 'Missing enabled parameter'}), 400

@app.route('/toggle_partial', methods=['POST'])
def toggle_partial():
    """Enable/disable partial profit taking"""
    data = request.get_json()
    if data and 'enabled' in data:
        TRADING_CONFIG['use_partial_profits'] = bool(data['enabled'])
        logging.info(f"Partial profits {'ENABLED' if TRADING_CONFIG['use_partial_profits'] else 'DISABLED'}")
        return jsonify({
            'success': True, 
            'partial_enabled': TRADING_CONFIG['use_partial_profits']
        })
    return jsonify({'error': 'Missing enabled parameter'}), 400

@app.route('/update_contrarian_rules', methods=['POST'])
def update_contrarian_rules():
    """Update contrarian trading rules"""
    data = request.get_json()
    if data and 'rules' in data:
        TRADING_CONFIG['contrarian_trading']['rules'] = data['rules']
        logging.info(f"Updated contrarian rules: {data['rules']}")
        return jsonify({
            'success': True, 
            'contrarian_rules': TRADING_CONFIG['contrarian_trading']['rules']
        })
    return jsonify({'error': 'Missing rules parameter'}), 400

@app.route('/force_optimize', methods=['POST'])
def force_optimize():
    """Manually trigger optimization"""
    try:
        learning_engine.optimize_parameters()
        # CRITICAL: Apply the learned parameters
        auto_manager.apply_learned_parameters()
        
        # Update best structures for all symbols
        for symbol in symbol_structure_performance.keys():
            update_best_structures_for_symbol(symbol)
        
        return jsonify({
            'success': True,
            'message': f'Optimization round {learning_engine.optimization_rounds} completed with parameter updates',
            'current_params': {
                'structure_scores': TRADING_CONFIG['structure_scores'],
                'contrarian_rules': TRADING_CONFIG['contrarian_trading']['rules'],
                'trailing_settings': {
                    'trailing_start_r': TRADING_CONFIG['trailing_start_r'],
                    'trailing_distance_atr': TRADING_CONFIG['trailing_distance_atr']
                },
                'partial_exits': TRADING_CONFIG['partial_exits']
            },
            'structure_optimization': {
                'symbols_optimized': len(symbol_structure_performance),
                'best_structures_updated': True
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train_ml', methods=['POST'])
def train_ml_model():
    """Manually trigger ML model training"""
    try:
        ml_model.train_model()
        return jsonify({
            'success': True,
            'message': f'ML model trained on {len(ml_model.training_data)} samples',
            'is_trained': ml_model.is_trained
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/reset_learning', methods=['POST'])
def reset_learning():
    """Reset learning memory"""
    try:
        with learning_lock:
            trading_memory.trades = []
            trading_memory.param_history = []
            trading_memory.performance_history = []
            trading_memory.state_action_rewards = []
            pending_learning_queue.clear()
            trading_memory.save_memory()
        
        for struct in structure_history:
            if 'dynamic_bonus' in structure_history[struct]:
                structure_history[struct]['dynamic_bonus'] = 0
        
        ml_model.training_data = []
        ml_model.is_trained = False
        
        best_price_tracker.tracked_positions = {}
        best_price_tracker.completed_trades = []
        best_price_tracker.mfe_mae_stats = {
            'winners': {'mfe_avg': 0, 'mae_avg': 0, 'count': 0},
            'losers': {'mfe_avg': 0, 'mae_avg': 0, 'count': 0},
            'by_structure': {},
            'by_confidence': {},
            'by_timeframe': {}
        }
        
        # Reset symbol structure performance
        symbol_structure_performance.clear()
        
        # Reset auto-manager
        auto_manager.changes_made = []
        auto_manager.last_optimization = datetime.now()
        
        return jsonify({
            'success': True,
            'message': 'Learning memory and ML model reset',
            'note': 'Symbol structure performance tracking also reset'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/test_ml', methods=['POST'])
def test_ml():
    """Test ML prediction with sample data"""
    try:
        data = request.get_json() or {}
        
        market_state = {
            'trends': {'m15': 'uptrend', 'h1': 'uptrend', 'h4': 'sideways'},
            'structures': ['swing_bos', 'order_block'],
            'confidence': 'HIGH'
        }
        
        decision_data = {
            'mtf_score': 75,
            'zone_score': 70,
            'structure_score': 35,
            'final_confidence': 'HIGH',
            'symbol': data.get('symbol', TRADING_CONFIG['default_symbol'])
        }
        
        features = ml_model.create_features(market_state, decision_data)
        
        entry_price = data.get('entry_price', 50000.0)
        direction = data.get('direction', 'buy')
        
        sl, tp = ml_model.predict_sl_tp(market_state, decision_data, entry_price, direction)
        
        return jsonify({
            'success': True,
            'ml_trained': ml_model.is_trained,
            'training_samples': len(ml_model.training_data),
            'features': features.flatten().tolist() if features is not None else None,
            'prediction': {
                'entry_price': entry_price,
                'sl': sl,
                'tp': tp,
                'sl_distance': abs(entry_price - sl),
                'tp_distance': abs(entry_price - tp),
                'risk_reward': abs(entry_price - tp) / abs(entry_price - sl) if sl != entry_price else 0
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/ml_performance', methods=['GET'])
def ml_performance():
    """Get ML model performance metrics"""
    try:
        if not ml_model.is_trained or len(ml_model.training_data) == 0:
            return jsonify({
                'trained': False,
                'message': 'Model not trained yet'
            })
        
        profits = [sample['profit'] for sample in ml_model.training_data]
        sl_multipliers = [sample['target'][0] for sample in ml_model.training_data]
        tp_multipliers = [sample['target'][1] for sample in ml_model.training_data]
        
        winning_trades = [p for p in profits if p > 0]
        losing_trades = [p for p in profits if p < 0]
        
        return jsonify({
            'trained': True,
            'total_samples': len(ml_model.training_data),
            'winning_samples': len(winning_trades),
            'losing_samples': len(losing_trades),
            'win_rate': len(winning_trades) / len(ml_model.training_data) if ml_model.training_data else 0,
            'avg_profit': np.mean(profits),
            'avg_sl_multiplier': np.mean(sl_multipliers),
            'avg_tp_multiplier': np.mean(tp_multipliers),
            'avg_risk_reward': np.mean(tp_multipliers) / np.mean(sl_multipliers) if np.mean(sl_multipliers) > 0 else 0,
            'recent_samples': ml_model.training_data[-10:] if len(ml_model.training_data) >= 10 else ml_model.training_data
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ===== TEST PER-SYMBOL FUNCTIONALITY =====

@app.route('/test_per_symbol', methods=['GET'])
def test_per_symbol():
    """Test per-symbol configuration"""
    test_symbol = 'BTCUSDm'
    config = get_symbol_config(test_symbol)
    structure_perf = get_symbol_structure_performance(test_symbol)
    
    return jsonify({
        'status': 'success',
        'symbol': test_symbol,
        'config': config,
        'structure_performance': {
            'best_structures': structure_perf.get('best_structures', []),
            'worst_structures': structure_perf.get('worst_structures', []),
            'total_trades': structure_perf.get('total_trades', 0)
        },
        'all_symbols': list(SYMBOL_CONFIGS.keys()),
        'symbols_with_structure_data': list(symbol_structure_performance.keys())
    })

@app.route('/test_processing/<symbol>', methods=['GET'])
def test_processing(symbol):
    """Test per-symbol processing for a specific symbol"""
    test_data = {
        'symbol': symbol,
        'price': '50000.0',
        'zones': {'premium': '0', 'discount': '1', 'equilibrium': '49500.0'},
        'structure': {
            'internal': {'bullish_bos': '1', 'bearish_bos': '0'}
        }
    }
    
    parsed = parse_pine_script_alert(test_data)
    should_trade, signal, conf, score, reason = evaluate_smc_structures(parsed, symbol=symbol)
    
    structure_perf = get_symbol_structure_performance(symbol)
    
    return jsonify({
        'symbol': symbol,
        'parsed': parsed,
        'should_trade': should_trade,
        'signal': signal,
        'confidence': conf,
        'score': score,
        'reason': reason,
        'symbol_config': get_symbol_config(symbol) if symbol in SYMBOL_CONFIGS else None,
        'structure_performance': {
            'best_structures': structure_perf.get('best_structures', []),
            'worst_structures': structure_perf.get('worst_structures', [])
        }
    })
# ===== MT5 INITIALIZATION =====

# ===== IMPROVED MT5 INITIALIZATION WITH AUTO-PATH DETECTION =====

def initialize_mt5():
    """Initialize MT5 connection with error handling and auto-path detection"""
    global INITIAL_BALANCE
    
    try:
        logging.info("Initializing MT5...")
        
        # Common MT5 paths to try
        common_paths = [
            MT5_CONFIG.get('path', ''),  # Try configured path first
            r"C:\Program Files\MetaTrader 5\terminal64.exe",
            r"C:\Program Files (x86)\MetaTrader 5\terminal64.exe",
            r"C:\Users\{}\AppData\Roaming\MetaQuotes\Terminal\terminal64.exe".format(os.environ.get('USERNAME', '')),
        ]
        
        # Remove empty strings
        common_paths = [p for p in common_paths if p]
        
        initialized = False
        
        # Try auto-detection first (no path)
        logging.info("Attempting MT5 auto-detection...")
        try:
            if mt5.initialize():
                logging.info("✅ MT5 auto-detection successful")
                initialized = True
        except Exception as e:
            logging.warning(f"Auto-detection failed: {e}")
        
        # If auto-detection failed, try each path
        if not initialized:
            for path in common_paths:
                if not os.path.exists(path):
                    continue
                
                logging.info(f"Trying path: {path}")
                try:
                    if mt5.initialize(path=path):
                        logging.info(f"✅ MT5 initialized with path: {path}")
                        initialized = True
                        break
                except Exception as e:
                    logging.warning(f"Failed with path {path}: {e}")
        
        if not initialized:
            # Try with login credentials
            logging.info("Attempting initialization with credentials...")
            try:
                if mt5.initialize(
                    login=MT5_CONFIG.get('login'),
                    password=MT5_CONFIG.get('password'),
                    server=MT5_CONFIG.get('server'),
                    timeout=60000
                ):
                    logging.info("✅ MT5 initialized with credentials")
                    initialized = True
            except Exception as e:
                logging.error(f"Credential initialization failed: {e}")
        
        if not initialized:
            error = mt5.last_error()
            logging.error(f"❌ All MT5 initialization attempts failed: {error}")
            logging.error("TROUBLESHOOTING:")
            logging.error("1. Ensure MT5 is installed")
            logging.error("2. Close all MT5 windows")
            logging.error("3. Run Python as Administrator")
            logging.error("4. Check MT5 path in MT5_CONFIG")
            return False
        
        # Verify connection
        terminal_info = mt5.terminal_info()
        if terminal_info is None:
            logging.error("Failed to get terminal info after initialization")
            mt5.shutdown()
            return False
        
        # Get account info
        account_info = mt5.account_info()
        if account_info is None:
            logging.warning("Failed to get account info (may need manual login)")
            logging.info("Please open MT5 and login manually")
            # Don't fail here - MT5 is connected, just not logged in
        
        # Set initial balance (if logged in)
        if account_info:
            INITIAL_BALANCE = account_info.balance
        
        logging.info(f"✅ MT5 INITIALIZED SUCCESSFULLY")
        logging.info(f"   Terminal: {terminal_info.name}")
        logging.info(f"   Company: {terminal_info.company}")
        logging.info(f"   Path: {terminal_info.path}")
        
        if account_info:
            logging.info(f"   Account: {account_info.login}")
            logging.info(f"   Server: {account_info.server}")
            logging.info(f"   Balance: ${account_info.balance:.2f}")
            logging.info(f"   Leverage: 1:{account_info.leverage}")
        else:
            logging.warning("   ⚠️ Not logged in - please login manually in MT5")
        
        return True
        
    except Exception as e:
        logging.error(f"❌ Error initializing MT5: {e}")
        logging.error(traceback.format_exc())
        return False

def shutdown_mt5():
    """Safely shutdown MT5 connection"""
    try:
        mt5.shutdown()
        logging.info("MT5 connection closed")
    except Exception as e:
        logging.error(f"Error shutting down MT5: {e}")

# ===== MAIN =====

if __name__ == '__main__':
    print("=" * 80)
    print("MT5 Trading Server v11.0 - SYMBOL-SPECIFIC STRUCTURE OPTIMIZATION")
    print("Identifies winning systems per symbol and trades only those")
    print("=" * 80)
    
    print(f"\n✅ NEW FEATURE: Symbol-Specific Structure Optimization")
    print(f"  1. Tracks structure performance PER SYMBOL")
    print(f"  2. Identifies BEST structures for each symbol")
    print(f"  3. Identifies WORST structures for each symbol")
    print(f"  4. Boosts scores for best structures")
    print(f"  5. Reduces scores for worst structures")
    print(f"  6. Auto-enables/disables structures based on performance")
    print(f"  7. Focuses trading on what works for each symbol")
    print(f"  8. Each symbol develops its own 'personality'")
    
    print(f"\n✅ CRITICAL FIXES APPLIED:")
    print(f"  1. Auto-manager FIXED: Now applies learned parameters")
    print(f"  2. New method: apply_learned_parameters() in AutoSymbolManager")
    print(f"  3. Parameter updates scheduled every 2 hours")
    print(f"  4. Stock symbols automatically restored")
    print(f"  5. No more accidental removal of traded symbols")
    print(f"  6. Full recovery endpoints added")
    
    print(f"\n✅ FEATURES:")
    print(f"  1. Per-symbol configuration and learning")
    print(f"  2. Symbol-specific structure scores, MTF weights, contrarian rules")
    print(f"  3. Individual risk multipliers per symbol")
    print(f"  4. Independent ATR multipliers per symbol")
    print(f"  5. MFE/MAE tracking with per-symbol insights")
    print(f"  6. ML predictions")
    print(f"  7. Trailing stops and partial profits")
    print(f"  8. Complete learning system with memory persistence")
    print(f"  9. FIXED AUTO-MANAGEMENT SYSTEM WITH PARAMETER UPDATES")
    print(f"  10. SYMBOL-SPECIFIC STRUCTURE OPTIMIZATION")
    
    print(f"\n✅ PROTECTION STATUS:")
    print(f"  Enabled: YES")
    print(f"  Protection: Symbols with trade history are PROTECTED")
    print(f"  Auto-removal: DISABLED for protected symbols")
    print(f"  Stock recovery: AUTO-ENABLED")
    print(f"  Parameter updates: ENABLED")
    print(f"  Structure optimization: ENABLED")
    
    print(f"\n✅ ML STATUS:")
    print(f"  Enabled: {ML_CONFIG['enabled']}")
    print(f"  Model trained: {ml_model.is_trained}")
    print(f"  Training samples: {len(ml_model.training_data)}")
    
    print(f"\n✅ TRADING FEATURES:")
    print(f"  Contrarian trading: {'ON' if TRADING_CONFIG['contrarian_trading']['enabled'] else 'OFF'}")
    print(f"  Self-learning: {'ON' if TRADING_CONFIG['self_learning']['enabled'] else 'OFF'}")
    print(f"  ML predictions: {'ON' if ML_CONFIG['enabled'] else 'OFF'}")
    print(f"  MFE/MAE tracking: ON")
    print(f"  Parameter updates: ACTIVE")
    print(f"  Protection: ACTIVE")
    print(f"  Symbol-specific structures: ACTIVE")
    
    print(f"\n✅ MONITORING ENDPOINTS:")
    print(f"  http://localhost:5000/ (Dashboard)")
    print(f"  http://localhost:5000/symbol_structure_performance (All symbols)")
    print(f"  http://localhost:5000/symbol_structure_performance/BTCUSDm (Single symbol)")
    print(f"  http://localhost:5000/force_update_best_structures (POST - Update)")
    print(f"  http://localhost:5000/get_structure_recommendations/BTCUSDm (Recommendations)")
    print(f"  http://localhost:5000/symbol_stats (All symbol stats)")
    print(f"  http://localhost:5000/symbol_stats/BTCUSDm (Single symbol)")
    print(f"  http://localhost:5000/compare_symbols (Symbol comparison)")
    print(f"  http://localhost:5000/auto_management_stats (Auto-management)")
    print(f"  http://localhost:5000/automation_summary (Summary)")
    print(f"  http://localhost:5000/test_per_symbol (Test endpoint)")
    print(f"  http://localhost:5000/debug_learning (Debug)")
    print(f"  http://localhost:5000/stats (General stats)")
    print(f"  http://localhost:5000/mfe_mae_stats (MFE/MAE stats)")
    print(f"  http://localhost:5000/audit_stock_data (Check stock data)")
    print(f"  http://localhost:5000/full_recover_stocks (POST - Full recovery)")
    print(f"  http://localhost:5000/verify_recovery (Verify recovery)")
    print(f"  http://localhost:5000/force_parameter_update (POST - Manual update)")
    print(f"  http://localhost:5000/force_optimize (POST - Full optimize + update)")
    
    print("\nConnecting to MT5...")
    mt5_connected = initialize_mt5()
    
    if mt5_connected:
        print("MT5 Connected")
        account = get_account_info()
        if account:
            print(f"Account: {account['login']}")
            print(f"Balance: ${account['balance']:.2f}")
    else:
        print("MT5 Connection Failed")
    
    print(f"\n{'TRADING ENABLED' if TRADING_CONFIG['enabled'] else 'TRADING DISABLED'}")
    print(f"Learning thread: STARTING...")
    print(f"Auto-management: ENABLED WITH PROTECTION")
    print(f"Parameter updates: ENABLED (every 2 hours)")
    print(f"Structure optimization: ENABLED")
    
    # Run position reconciliation on startup
    reconcile_closed_positions()
    
    # Ensure stocks are added back
    auto_manager.add_stocks_to_config()
    
    print("\n✅ Starting position manager...")
    manager_thread = Thread(target=position_manager_loop, daemon=True)
    manager_thread.start()
    
    print("\n✅ Starting async learning thread (with parameter updates)...")
    learning_thread = Thread(target=async_learning_loop, daemon=True)
    learning_thread.start()
    
    print("\n" + "=" * 80)
    print("✅ FIXED TRADING SERVER STARTING...")
    print("✅ SYMBOLS WITH TRADE HISTORY ARE PROTECTED!")
    print("✅ PARAMETER UPDATES NOW WORKING!")
    print("✅ IDENTIFIES WINNING SYSTEMS PER SYMBOL!")
    print("=" * 80 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

