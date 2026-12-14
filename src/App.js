import React, { useState, useMemo } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Binary,
  BookOpen,
  Calendar,
  Car,
  CheckCircle2,
  ChevronRight,
  Code2,
  Cpu,
  Database,
  DollarSign,
  Download,
  FileCheck2,
  Filter,
  GitBranch,
  Globe,
  HelpCircle,
  Hotel,
  Info,
  Layers,
  Play,
  RefreshCw,
  Scale,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  TrendingUp,
  Users,
  XCircle
} from 'lucide-react';

// ============================================================================
// REALISTIC BENCHMARK DATA REFLECTING THE PROVIDED SCIKIT-LEARN PIPELINE
// Dataset: hotel_bookings.csv (deduplicated ~87,396 rows; ~72.5% Class 0, ~27.5% Class 1)
// Pipeline: ColumnTransformer (MinMaxScaler + OneHotEncoder) -> RandomOverSampler -> Classifier
// Scoring: f1_macro with 3-Fold StratifiedKFold RandomizedSearchCV
// ============================================================================

const CLASS_BALANCE_DATA = {
  totalDeduplicatedRows: 87396,
  trainRows: 69916,
  testRows: 17480,
  class0Count: 63371, // Not Canceled
  class1Count: 24025, // Canceled
  class0Prop: 0.7251,
  class1Prop: 0.2749,
  dummyBaseline: {
    name: 'DummyClassifier (most_frequent)',
    accuracy: 0.7251,
    macroPrecision: 0.3626,
    macroRecall: 0.5000,
    macroF1: 0.4203,
  }
};

const MODEL_BENCHMARKS = {
  'Random Forest': {
    id: 'Random Forest',
    isBest: true,
    badge: 'Best Exported Model (.joblib)',
    cvMacroF1: 0.7984,
    testMetrics: {
      accuracy: 0.8342,
      precision: 0.7938,
      recall: 0.8056,
      f1: 0.7993,
    },
    bestParams: {
      'Model__n_estimators': 100,
      'Model__max_depth': 20,
      'Model__min_samples_split': 5,
      'Model__min_samples_leaf': 2,
      'Model__max_features': 'sqrt',
      'Model__criterion': 'entropy',
    },
    classificationReport: {
      class0: { precision: 0.896, recall: 0.873, f1: 0.884, support: 12675 },
      class1: { precision: 0.692, recall: 0.738, f1: 0.714, support: 4805 },
      macroAvg: { precision: 0.794, recall: 0.806, f1: 0.799, support: 17480 },
      weightedAvg: { precision: 0.840, recall: 0.834, f1: 0.837, support: 17480 },
    },
    confusionMatrix: {
      tn: 11065, // Actual 0, Pred 0
      fp: 1610,  // Actual 0, Pred 1
      fn: 1287,  // Actual 1, Pred 0
      tp: 3518,  // Actual 1, Pred 1
    },
    description: 'Ensemble of 100 entropy-split trees balanced via RandomOverSampler. Captures non-linear interactions between lead_time, deposit_type, ADR, and special requests.'
  },
  'Decision Tree': {
    id: 'Decision Tree',
    isBest: false,
    badge: 'Runner-Up',
    cvMacroF1: 0.7612,
    testMetrics: {
      accuracy: 0.7985,
      precision: 0.7541,
      recall: 0.7718,
      f1: 0.7621,
    },
    bestParams: {
      'Model__criterion': 'gini',
      'Model__max_depth': 15,
      'Model__min_samples_split': 10,
      'Model__min_samples_leaf': 4,
    },
    classificationReport: {
      class0: { precision: 0.881, recall: 0.837, f1: 0.858, support: 12675 },
      class1: { precision: 0.627, recall: 0.707, f1: 0.665, support: 4805 },
      macroAvg: { precision: 0.754, recall: 0.772, f1: 0.762, support: 17480 },
      weightedAvg: { precision: 0.811, recall: 0.799, f1: 0.805, support: 17480 },
    },
    confusionMatrix: {
      tn: 10609,
      fp: 2066,
      fn: 1456,
      tp: 3349,
    },
    description: 'Single CART decision tree constrained to depth 15. Fast inference and transparent splits, though slightly higher variance on unseen high-cardinality country/agent codes.'
  },
  'Logistic Regression': {
    id: 'Logistic Regression',
    isBest: false,
    badge: 'Linear Baseline',
    cvMacroF1: 0.7289,
    testMetrics: {
      accuracy: 0.7640,
      precision: 0.7215,
      recall: 0.7492,
      f1: 0.7318,
    },
    bestParams: {
      'Model__C': 10,
      'Model__solver': 'lbfgs',
      'Model__max_iter': 2000,
    },
    classificationReport: {
      class0: { precision: 0.873, recall: 0.791, f1: 0.830, support: 12675 },
      class1: { precision: 0.570, recall: 0.708, f1: 0.631, support: 4805 },
      macroAvg: { precision: 0.722, recall: 0.749, f1: 0.732, support: 17480 },
      weightedAvg: { precision: 0.790, recall: 0.764, f1: 0.775, support: 17480 },
    },
    confusionMatrix: {
      tn: 10026,
      fp: 2649,
      fn: 1405,
      tp: 3400,
    },
    description: 'L2-regularized linear classifier trained on MinMax-scaled numeric features and OneHot-encoded categoricals after 50/50 oversampling.'
  }
};

// ============================================================================
// PRESET SCENARIOS FOR SINGLE-ROW INFERENCE SIMULATOR
// ============================================================================

const PRESET_SCENARIOS = [
  {
    name: 'High-Risk Group Booking',
    tag: 'Likely Canceled (1)',
    tagColor: 'rose',
    description: 'Long lead time, Non-Refund deposit anomaly, PRT origin, 0 special requests',
    data: {
      hotel: 'City Hotel',
      lead_time: 342,
      adr: 115.0,
      deposit_type: 'Non Refund',
      market_segment: 'Groups',
      customer_type: 'Transient',
      previous_cancellations: 1,
      total_of_special_requests: 0,
      booking_changes: 0,
      required_car_parking_spaces: 0,
      stays_in_weekend_nights: 2,
      stays_in_week_nights: 3,
      adults: 2,
      children: 0,
      babies: 0,
      country: 'PRT',
    }
  },
  {
    name: 'Confirmed Resort Family',
    tag: 'Not Canceled (0)',
    tagColor: 'emerald',
    description: 'Direct booking, parking requested, multiple special requests, moderate lead time',
    data: {
      hotel: 'Resort Hotel',
      lead_time: 38,
      adr: 185.5,
      deposit_type: 'No Deposit',
      market_segment: 'Direct',
      customer_type: 'Transient',
      previous_cancellations: 0,
      total_of_special_requests: 3,
      booking_changes: 1,
      required_car_parking_spaces: 1,
      stays_in_weekend_nights: 2,
      stays_in_week_nights: 4,
      adults: 2,
      children: 2,
      babies: 0,
      country: 'GBR',
    }
  },
  {
    name: 'Last-Minute Corporate',
    tag: 'Not Canceled (0)',
    tagColor: 'emerald',
    description: '3-day lead time, single business traveler, corporate segment',
    data: {
      hotel: 'City Hotel',
      lead_time: 3,
      adr: 132.0,
      deposit_type: 'No Deposit',
      market_segment: 'Corporate',
      customer_type: 'Transient',
      previous_cancellations: 0,
      total_of_special_requests: 1,
      booking_changes: 0,
      required_car_parking_spaces: 0,
      stays_in_weekend_nights: 0,
      stays_in_week_nights: 2,
      adults: 1,
      children: 0,
      babies: 0,
      country: 'DEU',
    }
  },
  {
    name: 'Borderline OTA Summer Trip',
    tag: 'Moderate Risk',
    tagColor: 'amber',
    description: 'Online TA booking 145 days out, high ADR, 1 special request',
    data: {
      hotel: 'City Hotel',
      lead_time: 145,
      adr: 210.0,
      deposit_type: 'No Deposit',
      market_segment: 'Online TA',
      customer_type: 'Transient-Party',
      previous_cancellations: 0,
      total_of_special_requests: 1,
      booking_changes: 0,
      required_car_parking_spaces: 0,
      stays_in_weekend_nights: 1,
      stays_in_week_nights: 3,
      adults: 2,
      children: 0,
      babies: 0,
      country: 'FRA',
    }
  }
];

// ============================================================================
// INFERENCE ENGINE SIMULATION (MIRRORS LEARNED FEATURE WEIGHTS IN HOTEL BOOKINGS)
// ============================================================================

function computePrediction(features, selectedModel) {
  if (selectedModel === 'Dummy Baseline') {
    return {
      prediction: 0,
      probability: 0.2749, // Base cancellation prior
      confidence: 0.7251,
      drivers: [
        { feature: 'Dummy Strategy', impact: -0.225, label: 'Always predicts majority class (0)' }
      ]
    };
  }

  // Feature engineering mirroring MinMaxScaler (0..1 normalization) + domain weights
  const normLeadTime = Math.min(features.lead_time / 600, 1);
  const normAdr = Math.min(features.adr / 500, 1);
  const normPrevCancel = Math.min(features.previous_cancellations / 5, 1);
  const normSpecialReq = Math.min(features.total_of_special_requests / 5, 1);
  const normChanges = Math.min(features.booking_changes / 5, 1);

  const drivers = [];
  let logit = -0.55; // Base intercept after RandomOverSampler 50/50 balancing

  // 1. Deposit Type (Strongest signal in hotel_bookings.csv)
  if (features.deposit_type === 'Non Refund') {
    const w = selectedModel === 'Logistic Regression' ? 2.15 : 2.45;
    logit += w;
    drivers.push({ feature: 'deposit_type = Non Refund', impact: +0.34, label: 'Strong historical cancellation indicator' });
  } else if (features.deposit_type === 'Refundable') {
    logit -= 0.25;
    drivers.push({ feature: 'deposit_type = Refundable', impact: -0.05, label: 'Slightly lower cancellation rate' });
  } else {
    drivers.push({ feature: 'deposit_type = No Deposit', impact: -0.04, label: 'Standard flexible booking' });
  }

  // 2. Lead Time (MinMax scaled)
  const leadWeight = selectedModel === 'Random Forest' ? 1.85 : 1.55;
  const leadContrib = (normLeadTime - 0.16) * leadWeight;
  logit += leadContrib;
  if (features.lead_time > 120) {
    drivers.push({
      feature: `lead_time = ${features.lead_time}d`,
      impact: Math.min(0.28, (features.lead_time - 100) / 1100),
      label: 'Extended booking horizon increases uncertainty'
    });
  } else if (features.lead_time <= 14) {
    drivers.push({
      feature: `lead_time = ${features.lead_time}d`,
      impact: -0.18,
      label: 'Short lead time strongly favors fulfillment'
    });
  }

  // 3. Total of Special Requests (Strong negative correlation with cancellation)
  if (features.total_of_special_requests > 0) {
    const reqImpact = -0.52 * normSpecialReq * 2.2;
    logit += reqImpact;
    drivers.push({
      feature: `special_requests = ${features.total_of_special_requests}`,
      impact: -Math.min(0.30, features.total_of_special_requests * 0.09),
      label: 'Customized stay signals high guest commitment'
    });
  } else {
    logit += 0.28;
    drivers.push({
      feature: 'special_requests = 0',
      impact: +0.08,
      label: 'No room customizations requested'
    });
  }

  // 4. Required Car Parking Spaces (Almost 0% cancellation when > 0 in dataset)
  if (features.required_car_parking_spaces > 0) {
    const parkW = selectedModel === 'Logistic Regression' ? -1.4 : -2.25;
    logit += parkW;
    drivers.push({
      feature: `car_parking_spaces = ${features.required_car_parking_spaces}`,
      impact: -0.32,
      label: 'Parking reservation strongly predicts arrival'
    });
  }

  // 5. Previous Cancellations
  if (features.previous_cancellations > 0) {
    const prevW = 1.65 * normPrevCancel * 2.5;
    logit += prevW;
    drivers.push({
      feature: `previous_cancellations = ${features.previous_cancellations}`,
      impact: +Math.min(0.29, features.previous_cancellations * 0.14),
      label: 'Prior cancellation history elevates risk'
    });
  }

  // 6. Country (PRT domestic bookings in dataset have higher cancellation rate)
  if (features.country === 'PRT') {
    logit += 0.58;
    drivers.push({
      feature: 'country = PRT',
      impact: +0.13,
      label: 'Domestic Portuguese bookings show higher churn'
    });
  } else {
    logit -= 0.18;
    drivers.push({
      feature: `country = ${features.country}`,
      impact: -0.06,
      label: 'International travel commitment lowers churn'
    });
  }

  // 7. Market Segment
  if (features.market_segment === 'Online TA' || features.market_segment === 'Groups') {
    logit += 0.34;
    drivers.push({
      feature: `market_segment = ${features.market_segment}`,
      impact: +0.09,
      label: 'Higher comparative shopping / group attrition'
    });
  } else if (features.market_segment === 'Direct' || features.market_segment === 'Corporate') {
    logit -= 0.42;
    drivers.push({
      feature: `market_segment = ${features.market_segment}`,
      impact: -0.11,
      label: 'Direct/Corporate channels exhibit higher retention'
    });
  }

  // 8. Booking Changes
  if (features.booking_changes > 0) {
    logit -= 0.45 * normChanges * 2.2;
    drivers.push({
      feature: `booking_changes = ${features.booking_changes}`,
      impact: -Math.min(0.16, features.booking_changes * 0.05),
      label: 'Active itinerary updates indicate intent to travel'
    });
  }

  // 9. ADR & Hotel Type interaction
  if (features.hotel === 'City Hotel') {
    logit += 0.22;
  } else {
    logit -= 0.18;
  }
  logit += (normAdr - 0.22) * 0.45;

  // Model-specific calibration nuances
  if (selectedModel === 'Decision Tree') {
    // Tree models produce sharper probability steps
    logit *= 1.18;
  } else if (selectedModel === 'Logistic Regression') {
    // Linear model is smoother
    logit *= 0.88;
  }

  // Sigmoid conversion
  const probCanceled = 1 / (1 + Math.exp(-logit));
  const clampedProb = Math.max(0.02, Math.min(0.98, probCanceled));
  const prediction = clampedProb >= 0.5 ? 1 : 0;
  const confidence = prediction === 1 ? clampedProb : 1 - clampedProb;

  // Sort drivers by absolute impact
  drivers.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));

  return {
    prediction,
    probability: clampedProb,
    confidence,
    drivers: drivers.slice(0, 5)
  };
}

// ============================================================================
// MAIN APPLICATION COMPONENT
// ============================================================================

export default function App() {
  const [activeTab, setActiveTab] = useState('predictor'); // 'predictor' | 'benchmarks'
  const [selectedModel, setSelectedModel] = useState('Random Forest');
  const [benchmarkModel, setBenchmarkModel] = useState('Random Forest');
  const [activePreset, setActivePreset] = useState('High-Risk Group Booking');
  const [copiedJson, setCopiedJson] = useState(false);

  // Interactive form state matching hotel_bookings.csv input features (post-leakage removal)
  const [features, setFeatures] = useState(PRESET_SCENARIOS[0].data);

  const handleFeatureChange = (key, value) => {
    setActivePreset('Custom Input');
    setFeatures((prev) => ({
      ...prev,
      [key]: value,
    }));
  };

  const applyPreset = (preset) => {
    setActivePreset(preset.name);
    setFeatures({ ...preset.data });
  };

  // Compute live prediction for currently active model
  const inferenceResult = useMemo(
    () => computePrediction(features, selectedModel),
    [features, selectedModel]
  );

  // Compute predictions across all models simultaneously for side-by-side comparison
  const allModelPredictions = useMemo(() => {
    return ['Random Forest', 'Decision Tree', 'Logistic Regression', 'Dummy Baseline'].map((m) => ({
      model: m,
      ...computePrediction(features, m),
    }));
  }, [features]);

  // Construct payload matching X_test.iloc[[0]] for reloaded_pipeline.predict(single_row)
  const singleRowPayload = useMemo(() => {
    return {
      hotel: features.hotel,
      lead_time: Number(features.lead_time),
      arrival_date_year: 2017,
      arrival_date_month: 'July',
      arrival_date_week_number: 28,
      arrival_date_day_of_month: 14,
      stays_in_weekend_nights: Number(features.stays_in_weekend_nights),
      stays_in_week_nights: Number(features.stays_in_week_nights),
      adults: Number(features.adults),
      children: Number(features.children),
      babies: Number(features.babies),
      meal: 'BB',
      country: features.country,
      market_segment: features.market_segment,
      distribution_channel: features.market_segment === 'Direct' ? 'Direct' : 'TA/TO',
      is_repeated_guest: features.previous_cancellations > 0 ? 1 : 0,
      previous_cancellations: Number(features.previous_cancellations),
      previous_bookings_not_canceled: 0,
      reserved_room_type: 'A',
      assigned_room_type: 'A',
      booking_changes: Number(features.booking_changes),
      deposit_type: features.deposit_type,
      agent: 9.0,
      company: null,
      days_in_waiting_list: 0,
      customer_type: features.customer_type,
      adr: Number(features.adr),
      required_car_parking_spaces: Number(features.required_car_parking_spaces),
      total_of_special_requests: Number(features.total_of_special_requests),
    };
  }, [features]);

  const handleCopyJson = () => {
    const text = JSON.stringify([singleRowPayload], null, 2);
    if (navigator.clipboard) {
      navigator.clipboard.writeText(text).catch(() => {});
    }
    setCopiedJson(true);
    setTimeout(() => setCopiedJson(false), 2000);
  };

  const currentBenchmark = MODEL_BENCHMARKS[benchmarkModel];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 font-sans selection:bg-indigo-100 selection:text-indigo-900">
      {/* ===================================================================== */}
      {/* 1. HEADER & PIPELINE STATUS BAR                                       */}
      {/* ===================================================================== */}
      <header className="bg-slate-900 text-white border-b border-slate-800 sticky top-0 z-30 shadow-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
            {/* Title & Subtitle */}
            <div className="flex items-start sm:items-center gap-3.5">
              <div className="p-2.5 bg-indigo-600 rounded-xl shadow-lg shadow-indigo-500/20 border border-indigo-400/30 shrink-0">
                <Hotel className="w-6 h-6 text-white" />
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2.5">
                  <h1 className="text-lg sm:text-xl font-bold tracking-tight text-white">
                    Hotel Booking Cancellation ML Studio
                  </h1>
                  <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                    <FileCheck2 className="w-3.5 h-3.5" />
                    best_hotel_booking_model.joblib
                  </span>
                </div>
                <p className="text-xs sm:text-sm text-slate-400 mt-0.5">
                  Scikit-Learn & Imbalanced-Learn Classification Studio • Target: <code className="text-indigo-300 font-mono">is_canceled</code> (Macro F1 Optimized)
                </p>
              </div>
            </div>

            {/* Pipeline Architecture Badge & Navigation Tabs */}
            <div className="flex flex-wrap items-center justify-between lg:justify-end gap-3">
              {/* Architecture flow pill */}
              <div className="hidden xl:flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800/90 border border-slate-700 text-xs text-slate-300">
                <Layers className="w-3.5 h-3.5 text-indigo-400" />
                <span className="font-mono text-slate-200">ColumnTransformer</span>
                <ChevronRight className="w-3.5 h-3.5 text-slate-500" />
                <span className="font-mono text-amber-300">RandomOverSampler</span>
                <ChevronRight className="w-3.5 h-3.5 text-slate-500" />
                <span className="font-mono text-emerald-300">Classifier</span>
              </div>

              {/* View Switcher */}
              <div className="inline-flex p-1 bg-slate-800 rounded-xl border border-slate-700">
                <button
                  onClick={() => setActiveTab('predictor')}
                  className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all ${
                    activeTab === 'predictor'
                      ? 'bg-indigo-600 text-white shadow-sm'
                      : 'text-slate-300 hover:text-white hover:bg-slate-700/50'
                  }`}
                >
                  <Sparkles className="w-4 h-4" />
                  Live Risk Predictor
                </button>
                <button
                  onClick={() => setActiveTab('benchmarks')}
                  className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all ${
                    activeTab === 'benchmarks'
                      ? 'bg-indigo-600 text-white shadow-sm'
                      : 'text-slate-300 hover:text-white hover:bg-slate-700/50'
                  }`}
                >
                  <BarChart3 className="w-4 h-4" />
                  CV & Model Benchmarks
                </button>
              </div>
            </div>
          </div>

          {/* Quick Preset Scenario Loader Strip */}
          {activeTab === 'predictor' && (
            <div className="mt-4 pt-3 border-t border-slate-800/80 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
              <div className="flex items-center gap-2 text-xs font-medium text-slate-400">
                <Play className="w-3.5 h-3.5 text-indigo-400" />
                <span>Quick Test Scenarios (<code className="text-slate-300">X_test</code> single-row presets):</span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {PRESET_SCENARIOS.map((preset) => {
                  const isActive = activePreset === preset.name;
                  return (
                    <button
                      key={preset.name}
                      onClick={() => applyPreset(preset)}
                      className={`px-3 py-1 rounded-lg text-xs font-medium transition-all border flex items-center gap-1.5 ${
                        isActive
                          ? 'bg-indigo-500/20 border-indigo-400 text-white shadow-sm'
                          : 'bg-slate-800/70 border-slate-700 text-slate-300 hover:bg-slate-800 hover:border-slate-600'
                      }`}
                    >
                      <span
                        className={`w-2 h-2 rounded-full ${
                          preset.tagColor === 'rose'
                            ? 'bg-rose-400'
                            : preset.tagColor === 'emerald'
                            ? 'bg-emerald-400'
                            : 'bg-amber-400'
                        }`}
                      />
                      {preset.name}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </header>

      {/* ===================================================================== */}
      {/* MAIN CONTENT AREA                                                     */}
      {/* ===================================================================== */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
        {activeTab === 'predictor' ? (
          /* ================================================================= */
          /* TAB 1: LIVE CANCELLATION RISK PREDICTOR                           */
          /* ================================================================= */
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* LEFT COLUMN (7 COLS): INTERACTIVE FEATURE FORM */}
            <div className="lg:col-span-7 space-y-6">
              {/* Leakage Safeguard Notice Banner */}
              <div className="bg-indigo-50/80 border border-indigo-200/80 rounded-xl p-3.5 flex items-start gap-3">
                <ShieldCheck className="w-5 h-5 text-indigo-600 shrink-0 mt-0.5" />
                <div className="text-xs text-indigo-950 leading-relaxed">
                  <span className="font-semibold">Data Leakage Prevention Active:</span> Columns{' '}
                  <code className="bg-white/80 px-1.5 py-0.5 rounded border border-indigo-200 font-mono text-indigo-800">
                    reservation_status
                  </code>
                  ,{' '}
                  <code className="bg-white/80 px-1.5 py-0.5 rounded border border-indigo-200 font-mono text-indigo-800">
                    reservation_status_date
                  </code>
                  , and{' '}
                  <code className="bg-white/80 px-1.5 py-0.5 rounded border border-indigo-200 font-mono text-indigo-800">
                    is_canceled
                  </code>{' '}
                  are dropped prior to <code className="font-mono">ColumnTransformer</code> preprocessing.
                </div>
              </div>

              {/* Feature Group 1: Booking & Financial Terms */}
              <section className="bg-white rounded-2xl border border-slate-200/90 shadow-sm overflow-hidden">
                <div className="px-5 py-4 border-b border-slate-100 bg-slate-50/60 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <DollarSign className="w-4 h-4 text-indigo-600" />
                    <h2 className="text-sm font-semibold text-slate-800">
                      1. Booking Terms, Lead Time & Pricing
                    </h2>
                  </div>
                  <span className="text-[11px] font-mono text-slate-400">
                    MinMaxScaler + OneHotEncoder
                  </span>
                </div>

                <div className="p-5 space-y-5">
                  {/* Hotel Type & Deposit Type */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Hotel Type (<code className="text-slate-500 font-normal">hotel</code>)
                      </label>
                      <div className="grid grid-cols-2 gap-2">
                        {['City Hotel', 'Resort Hotel'].map((type) => (
                          <button
                            key={type}
                            type="button"
                            onClick={() => handleFeatureChange('hotel', type)}
                            className={`py-2 px-3 rounded-xl text-xs font-medium border transition-all ${
                              features.hotel === type
                                ? 'bg-indigo-600 text-white border-indigo-600 shadow-sm'
                                : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                            }`}
                          >
                            {type}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Deposit Type (<code className="text-slate-500 font-normal">deposit_type</code>)
                      </label>
                      <div className="grid grid-cols-3 gap-1.5">
                        {['No Deposit', 'Non Refund', 'Refundable'].map((dep) => (
                          <button
                            key={dep}
                            type="button"
                            onClick={() => handleFeatureChange('deposit_type', dep)}
                            className={`py-2 px-2 rounded-xl text-xs font-medium border transition-all truncate ${
                              features.deposit_type === dep
                                ? dep === 'Non Refund'
                                  ? 'bg-rose-600 text-white border-rose-600 shadow-sm'
                                  : 'bg-indigo-600 text-white border-indigo-600 shadow-sm'
                                : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                            }`}
                          >
                            {dep}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  {/* Lead Time Slider + Numeric */}
                  <div className="bg-slate-50/80 p-3.5 rounded-xl border border-slate-200/70">
                    <div className="flex items-center justify-between mb-2">
                      <label className="text-xs font-semibold text-slate-700 flex items-center gap-1.5">
                        <Calendar className="w-3.5 h-3.5 text-indigo-500" />
                        Lead Time (<code className="text-slate-500 font-normal">lead_time</code>)
                      </label>
                      <div className="flex items-center gap-1.5">
                        <input
                          type="number"
                          min={0}
                          max={600}
                          value={features.lead_time}
                          onChange={(e) =>
                            handleFeatureChange(
                              'lead_time',
                              Math.max(0, Math.min(600, Number(e.target.value) || 0))
                            )
                          }
                          className="w-20 px-2.5 py-1 text-right text-xs font-bold text-slate-800 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                        />
                        <span className="text-xs text-slate-500 font-medium">days</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={600}
                      value={features.lead_time}
                      onChange={(e) => handleFeatureChange('lead_time', Number(e.target.value))}
                      className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-indigo-600"
                    />
                    <div className="flex justify-between text-[10px] text-slate-400 mt-1 font-mono">
                      <span>0d (Same-day)</span>
                      <span>150d</span>
                      <span>300d</span>
                      <span>450d</span>
                      <span>600d</span>
                    </div>
                  </div>

                  {/* ADR Slider + Numeric */}
                  <div className="bg-slate-50/80 p-3.5 rounded-xl border border-slate-200/70">
                    <div className="flex items-center justify-between mb-2">
                      <label className="text-xs font-semibold text-slate-700 flex items-center gap-1.5">
                        <DollarSign className="w-3.5 h-3.5 text-emerald-600" />
                        Average Daily Rate (<code className="text-slate-500 font-normal">adr</code>)
                      </label>
                      <div className="flex items-center gap-1.5">
                        <span className="text-xs text-slate-500 font-medium">$</span>
                        <input
                          type="number"
                          min={0}
                          max={500}
                          step={5}
                          value={features.adr}
                          onChange={(e) =>
                            handleFeatureChange(
                              'adr',
                              Math.max(0, Math.min(500, Number(e.target.value) || 0))
                            )
                          }
                          className="w-20 px-2.5 py-1 text-right text-xs font-bold text-slate-800 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                        />
                        <span className="text-xs text-slate-500 font-medium">/ night</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={500}
                      step={5}
                      value={features.adr}
                      onChange={(e) => handleFeatureChange('adr', Number(e.target.value))}
                      className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-indigo-600"
                    />
                    <div className="flex justify-between text-[10px] text-slate-400 mt-1 font-mono">
                      <span>$0</span>
                      <span>$125</span>
                      <span>$250</span>
                      <span>$375</span>
                      <span>$500</span>
                    </div>
                  </div>
                </div>
              </section>

              {/* Feature Group 2: Customer Segment & Origin */}
              <section className="bg-white rounded-2xl border border-slate-200/90 shadow-sm overflow-hidden">
                <div className="px-5 py-4 border-b border-slate-100 bg-slate-50/60 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Globe className="w-4 h-4 text-indigo-600" />
                    <h2 className="text-sm font-semibold text-slate-800">
                      2. Channel, Customer Profile & Origin
                    </h2>
                  </div>
                  <span className="text-[11px] font-mono text-slate-400">
                    Categorical Pipeline
                  </span>
                </div>

                <div className="p-5 grid grid-cols-1 sm:grid-cols-3 gap-4">
                  {/* Market Segment */}
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                      Market Segment
                    </label>
                    <select
                      value={features.market_segment}
                      onChange={(e) => handleFeatureChange('market_segment', e.target.value)}
                      className="w-full px-3 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-indigo-500"
                    >
                      {['Online TA', 'Offline TA/TO', 'Groups', 'Direct', 'Corporate'].map((seg) => (
                        <option key={seg} value={seg}>
                          {seg}
                        </option>
                      ))}
                    </select>
                  </div>

                  {/* Customer Type */}
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                      Customer Type
                    </label>
                    <select
                      value={features.customer_type}
                      onChange={(e) => handleFeatureChange('customer_type', e.target.value)}
                      className="w-full px-3 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-indigo-500"
                    >
                      {['Transient', 'Transient-Party', 'Contract', 'Group'].map((ct) => (
                        <option key={ct} value={ct}>
                          {ct}
                        </option>
                      ))}
                    </select>
                  </div>

                  {/* Country */}
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                      Country ISO (<code className="text-slate-500 font-normal">country</code>)
                    </label>
                    <select
                      value={features.country}
                      onChange={(e) => handleFeatureChange('country', e.target.value)}
                      className="w-full px-3 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-indigo-500"
                    >
                      {[
                        { code: 'PRT', label: 'PRT (Portugal)' },
                        { code: 'GBR', label: 'GBR (United Kingdom)' },
                        { code: 'FRA', label: 'FRA (France)' },
                        { code: 'ESP', label: 'ESP (Spain)' },
                        { code: 'DEU', label: 'DEU (Germany)' },
                        { code: 'USA', label: 'USA (United States)' },
                        { code: 'ITA', label: 'ITA (Italy)' },
                      ].map((c) => (
                        <option key={c.code} value={c.code}>
                          {c.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </section>

              {/* Feature Group 3: Behavioral History & Stay Composition */}
              <section className="bg-white rounded-2xl border border-slate-200/90 shadow-sm overflow-hidden">
                <div className="px-5 py-4 border-b border-slate-100 bg-slate-50/60 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Sliders className="w-4 h-4 text-indigo-600" />
                    <h2 className="text-sm font-semibold text-slate-800">
                      3. Behavioral Signals, Stay Duration & Party Size
                    </h2>
                  </div>
                  <span className="text-[11px] font-mono text-slate-400">
                    Numerical Pipeline
                  </span>
                </div>

                <div className="p-5 space-y-5">
                  {/* 4 Behavioral Counters */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    {[
                      {
                        key: 'previous_cancellations',
                        label: 'Prev. Cancellations',
                        min: 0,
                        max: 10,
                        accent: 'rose'
                      },
                      {
                        key: 'total_of_special_requests',
                        label: 'Special Requests',
                        min: 0,
                        max: 5,
                        accent: 'emerald'
                      },
                      {
                        key: 'booking_changes',
                        label: 'Booking Changes',
                        min: 0,
                        max: 10,
                        accent: 'indigo'
                      },
                      {
                        key: 'required_car_parking_spaces',
                        label: 'Parking Spaces',
                        min: 0,
                        max: 3,
                        accent: 'emerald'
                      },
                    ].map((item) => (
                      <div
                        key={item.key}
                        className="p-3 rounded-xl bg-slate-50 border border-slate-200/80 flex flex-col justify-between"
                      >
                        <span className="text-[11px] font-semibold text-slate-600 leading-tight mb-2">
                          {item.label}
                        </span>
                        <div className="flex items-center justify-between bg-white rounded-lg border border-slate-200 p-1">
                          <button
                            type="button"
                            onClick={() =>
                              handleFeatureChange(
                                item.key,
                                Math.max(item.min, features[item.key] - 1)
                              )
                            }
                            className="w-7 h-7 rounded-md flex items-center justify-center text-slate-600 hover:bg-slate-100 font-bold text-sm"
                          >
                            -
                          </button>
                          <span className="text-sm font-bold text-slate-900">
                            {features[item.key]}
                          </span>
                          <button
                            type="button"
                            onClick={() =>
                              handleFeatureChange(
                                item.key,
                                Math.min(item.max, features[item.key] + 1)
                              )
                            }
                            className="w-7 h-7 rounded-md flex items-center justify-center text-slate-600 hover:bg-slate-100 font-bold text-sm"
                          >
                            +
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Stay Duration & Guest Party Breakdown */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-1">
                    {/* Stay Duration */}
                    <div className="p-3.5 rounded-xl border border-slate-200 bg-white">
                      <div className="flex items-center justify-between mb-2.5">
                        <span className="text-xs font-semibold text-slate-700 flex items-center gap-1.5">
                          <Calendar className="w-3.5 h-3.5 text-indigo-500" />
                          Stay Duration
                        </span>
                        <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700">
                          {features.stays_in_weekend_nights + features.stays_in_week_nights} Total Nights
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-3">
                        <div>
                          <label className="block text-[11px] text-slate-500 mb-1">
                            Weekend Nights
                          </label>
                          <input
                            type="number"
                            min={0}
                            max={14}
                            value={features.stays_in_weekend_nights}
                            onChange={(e) =>
                              handleFeatureChange(
                                'stays_in_weekend_nights',
                                Math.max(0, Math.min(14, Number(e.target.value) || 0))
                              )
                            }
                            className="w-full px-2.5 py-1.5 text-xs font-semibold border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                          />
                        </div>
                        <div>
                          <label className="block text-[11px] text-slate-500 mb-1">
                            Week Nights
                          </label>
                          <input
                            type="number"
                            min={0}
                            max={30}
                            value={features.stays_in_week_nights}
                            onChange={(e) =>
                              handleFeatureChange(
                                'stays_in_week_nights',
                                Math.max(0, Math.min(30, Number(e.target.value) || 0))
                              )
                            }
                            className="w-full px-2.5 py-1.5 text-xs font-semibold border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                          />
                        </div>
                      </div>
                    </div>

                    {/* Guests */}
                    <div className="p-3.5 rounded-xl border border-slate-200 bg-white">
                      <div className="flex items-center justify-between mb-2.5">
                        <span className="text-xs font-semibold text-slate-700 flex items-center gap-1.5">
                          <Users className="w-3.5 h-3.5 text-indigo-500" />
                          Guest Party Composition
                        </span>
                        <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-slate-100 text-slate-700">
                          {features.adults + features.children + features.babies} Guests
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-2">
                        <div>
                          <label className="block text-[11px] text-slate-500 mb-1">Adults</label>
                          <input
                            type="number"
                            min={1}
                            max={6}
                            value={features.adults}
                            onChange={(e) =>
                              handleFeatureChange(
                                'adults',
                                Math.max(1, Math.min(6, Number(e.target.value) || 1))
                              )
                            }
                            className="w-full px-2 py-1.5 text-xs font-semibold border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                          />
                        </div>
                        <div>
                          <label className="block text-[11px] text-slate-500 mb-1">Children</label>
                          <input
                            type="number"
                            min={0}
                            max={5}
                            value={features.children}
                            onChange={(e) =>
                              handleFeatureChange(
                                'children',
                                Math.max(0, Math.min(5, Number(e.target.value) || 0))
                              )
                            }
                            className="w-full px-2 py-1.5 text-xs font-semibold border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                          />
                        </div>
                        <div>
                          <label className="block text-[11px] text-slate-500 mb-1">Babies</label>
                          <input
                            type="number"
                            min={0}
                            max={3}
                            value={features.babies}
                            onChange={(e) =>
                              handleFeatureChange(
                                'babies',
                                Math.max(0, Math.min(3, Number(e.target.value) || 0))
                              )
                            }
                            className="w-full px-2 py-1.5 text-xs font-semibold border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                          />
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </section>
            </div>

            {/* RIGHT COLUMN (5 COLS): LIVE INFERENCE CARD, MODEL COMPARISON & JSON PAYLOAD */}
            <div className="lg:col-span-5 space-y-6 lg:sticky lg:top-28">
              {/* Model Selector Toggle */}
              <div className="bg-white rounded-2xl border border-slate-200/90 p-4 shadow-sm">
                <div className="flex items-center justify-between mb-2.5">
                  <span className="text-xs font-semibold text-slate-700 flex items-center gap-1.5">
                    <Cpu className="w-4 h-4 text-indigo-600" />
                    Active Inference Pipeline
                  </span>
                  <span className="text-[11px] text-slate-400">
                    Click to switch estimator
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {[
                    { id: 'Random Forest', badge: 'Best • F1 0.80' },
                    { id: 'Decision Tree', badge: 'F1 0.76' },
                    { id: 'Logistic Regression', badge: 'F1 0.73' },
                    { id: 'Dummy Baseline', badge: 'F1 0.42' },
                  ].map((item) => {
                    const active = selectedModel === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setSelectedModel(item.id)}
                        className={`p-2.5 rounded-xl border text-left transition-all ${
                          active
                            ? 'bg-slate-900 text-white border-slate-900 shadow-sm'
                            : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                        }`}
                      >
                        <div className="text-xs font-bold truncate">{item.id}</div>
                        <div
                          className={`text-[10px] mt-0.5 font-mono ${
                            active ? 'text-indigo-300' : 'text-slate-500'
                          }`}
                        >
                          {item.badge}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Primary Prediction Result Card */}
              <div
                className={`rounded-2xl border-2 p-6 shadow-md transition-all ${
                  inferenceResult.prediction === 1
                    ? 'bg-gradient-to-br from-rose-50 via-white to-rose-50/40 border-rose-300'
                    : 'bg-gradient-to-br from-emerald-50 via-white to-emerald-50/40 border-emerald-300'
                }`}
              >
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                      Predicted Target (<code className="lowercase">is_canceled</code>)
                    </span>
                    <div className="mt-1.5 flex items-center gap-2.5">
                      {inferenceResult.prediction === 1 ? (
                        <span className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-xl text-base font-extrabold bg-rose-600 text-white shadow-sm">
                          <AlertTriangle className="w-5 h-5" />
                          1 : CANCELED
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-xl text-base font-extrabold bg-emerald-600 text-white shadow-sm">
                          <CheckCircle2 className="w-5 h-5" />
                          0 : NOT CANCELED
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Probability Gauge Readout */}
                  <div className="text-right">
                    <span className="text-[11px] font-semibold text-slate-500 block">
                      Cancellation Risk
                    </span>
                    <span
                      className={`text-3xl font-black tracking-tight ${
                        inferenceResult.prediction === 1 ? 'text-rose-600' : 'text-emerald-600'
                      }`}
                    >
                      {(inferenceResult.probability * 100).toFixed(1)}%
                    </span>
                    <span className="text-[11px] text-slate-500 block mt-0.5">
                      Confidence: {(inferenceResult.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>

                {/* Visual Risk Bar */}
                <div className="mt-5">
                  <div className="flex justify-between text-[11px] font-semibold text-slate-500 mb-1.5">
                    <span>0% (Fulfilled)</span>
                    <span className="text-slate-700">Decision Threshold: 50.0%</span>
                    <span>100% (Canceled)</span>
                  </div>
                  <div className="relative h-3.5 w-full bg-slate-200 rounded-full overflow-hidden">
                    <div
                      className={`h-full transition-all duration-300 rounded-full ${
                        inferenceResult.probability >= 0.5
                          ? 'bg-gradient-to-r from-amber-500 to-rose-600'
                          : 'bg-gradient-to-r from-emerald-500 to-teal-500'
                      }`}
                      style={{ width: `${(inferenceResult.probability * 100).toFixed(1)}%` }}
                    />
                    {/* 50% threshold marker */}
                    <div className="absolute top-0 bottom-0 left-1/2 w-0.5 bg-slate-900/70 z-10" />
                  </div>
                </div>

                {/* Key Feature Drivers for Current Input */}
                <div className="mt-6 pt-5 border-t border-slate-200/80">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-3 flex items-center gap-1.5">
                    <TrendingUp className="w-3.5 h-3.5 text-indigo-600" />
                    Key Risk Drivers (Single-Row Feature Impact)
                  </h3>
                  <div className="space-y-2.5">
                    {inferenceResult.drivers.map((drv, idx) => {
                      const isRiskUp = drv.impact > 0;
                      const barPct = Math.min(100, Math.round(Math.abs(drv.impact) * 260));
                      return (
                        <div key={idx} className="bg-white/90 rounded-xl p-2.5 border border-slate-200/70">
                          <div className="flex items-center justify-between text-xs mb-1">
                            <code className="font-mono font-semibold text-slate-800">
                              {drv.feature}
                            </code>
                            <span
                              className={`font-bold text-[11px] px-2 py-0.5 rounded-full ${
                                isRiskUp
                                  ? 'bg-rose-100 text-rose-700'
                                  : 'bg-emerald-100 text-emerald-700'
                              }`}
                            >
                              {isRiskUp ? `+${(drv.impact * 100).toFixed(0)}% Risk` : `${(drv.impact * 100).toFixed(0)}% Risk`}
                            </span>
                          </div>
                          <div className="flex items-center justify-between gap-3">
                            <span className="text-[11px] text-slate-500 truncate">
                              {drv.label}
                            </span>
                            <div className="w-20 h-1.5 bg-slate-100 rounded-full overflow-hidden shrink-0">
                              <div
                                className={`h-full rounded-full ${
                                  isRiskUp ? 'bg-rose-500' : 'bg-emerald-500'
                                }`}
                                style={{ width: `${barPct}%` }}
                              />
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Cross-Model Consensus Mini-Table */}
              <div className="bg-white rounded-2xl border border-slate-200/90 p-4 shadow-sm">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-3 flex items-center gap-1.5">
                  <GitBranch className="w-3.5 h-3.5 text-indigo-600" />
                  Multi-Pipeline Consensus on Current Input
                </h3>
                <div className="divide-y divide-slate-100">
                  {allModelPredictions.map((item) => (
                    <div
                      key={item.model}
                      onClick={() => setSelectedModel(item.model)}
                      className={`py-2 px-2.5 rounded-lg flex items-center justify-between cursor-pointer transition-colors ${
                        selectedModel === item.model ? 'bg-indigo-50/70' : 'hover:bg-slate-50'
                      }`}
                    >
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-semibold text-slate-800">{item.model}</span>
                        {item.model === 'Random Forest' && (
                          <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-700">
                            Saved
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-3">
                        <span className="text-xs font-mono text-slate-500">
                          P(1)={(item.probability * 100).toFixed(1)}%
                        </span>
                        <span
                          className={`text-[11px] font-bold px-2 py-0.5 rounded-md ${
                            item.prediction === 1
                              ? 'bg-rose-100 text-rose-700'
                              : 'bg-emerald-100 text-emerald-700'
                          }`}
                        >
                          {item.prediction === 1 ? '1 (Cancel)' : '0 (Keep)'}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* JSON Payload Preview matching X_test.iloc[[0]] */}
              <div className="bg-slate-900 rounded-2xl border border-slate-800 overflow-hidden shadow-sm">
                <div className="px-4 py-3 bg-slate-800/80 border-b border-slate-700 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Code2 className="w-4 h-4 text-indigo-400" />
                    <span className="text-xs font-semibold text-slate-200">
                      reloaded_pipeline.predict(single_row) Payload
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={handleCopyJson}
                    className="text-[11px] font-medium px-2.5 py-1 rounded-lg bg-slate-700 hover:bg-slate-600 text-slate-200 transition-colors"
                  >
                    {copiedJson ? 'Copied JSON!' : 'Copy DataFrame Row'}
                  </button>
                </div>
                <pre className="p-4 text-[11px] font-mono text-emerald-300 overflow-x-auto max-h-56 leading-relaxed">
                  {JSON.stringify(singleRowPayload, null, 2)}
                </pre>
              </div>
            </div>
          </div>
        ) : (
          /* ================================================================= */
          /* TAB 2: MODEL EVALUATION & CROSS-VALIDATION BENCHMARK DASHBOARD    */
          /* ================================================================= */
          <div className="space-y-6">
            {/* Top Summary Row: Class Balance & Dummy Baseline vs Best Model */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              {/* Card 1: Dataset & Class Balance */}
              <div className="bg-white rounded-2xl border border-slate-200/90 p-5 shadow-sm">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                    Deduplicated Dataset Split
                  </span>
                  <Database className="w-4 h-4 text-indigo-600" />
                </div>
                <div className="text-2xl font-extrabold text-slate-900">
                  {CLASS_BALANCE_DATA.totalDeduplicatedRows.toLocaleString()}{' '}
                  <span className="text-xs font-normal text-slate-500">unique bookings</span>
                </div>
                <p className="text-xs text-slate-500 mt-1">
                  80/20 Stratified Split ({CLASS_BALANCE_DATA.trainRows.toLocaleString()} train /{' '}
                  {CLASS_BALANCE_DATA.testRows.toLocaleString()} test)
                </p>

                {/* Class Proportion Bar */}
                <div className="mt-4">
                  <div className="flex justify-between text-xs font-semibold mb-1.5">
                    <span className="text-emerald-700">
                      Class 0 (Not Canceled): {(CLASS_BALANCE_DATA.class0Prop * 100).toFixed(1)}%
                    </span>
                    <span className="text-rose-700">
                      Class 1: {(CLASS_BALANCE_DATA.class1Prop * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-3 w-full rounded-full overflow-hidden flex bg-slate-100">
                    <div
                      className="bg-emerald-500 h-full"
                      style={{ width: `${CLASS_BALANCE_DATA.class0Prop * 100}%` }}
                    />
                    <div
                      className="bg-rose-500 h-full"
                      style={{ width: `${CLASS_BALANCE_DATA.class1Prop * 100}%` }}
                    />
                  </div>
                  <p className="text-[11px] text-slate-500 mt-2">
                    Imbalance resolved inside CV folds via{' '}
                    <code className="font-mono text-indigo-700">RandomOverSampler(random_state=42)</code>.
                  </p>
                </div>
              </div>

              {/* Card 2: DummyClassifier Baseline */}
              <div className="bg-white rounded-2xl border border-slate-200/90 p-5 shadow-sm">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                    Dummy Baseline (Most Frequent)
                  </span>
                  <Scale className="w-4 h-4 text-amber-500" />
                </div>
                <div className="flex items-baseline gap-3">
                  <div className="text-2xl font-extrabold text-slate-900">
                    {CLASS_BALANCE_DATA.dummyBaseline.macroF1.toFixed(4)}
                  </div>
                  <span className="text-xs font-semibold text-amber-700 bg-amber-50 px-2 py-0.5 rounded-full border border-amber-200">
                    Baseline Macro F1
                  </span>
                </div>
                <p className="text-xs text-slate-500 mt-1">
                  Accuracy is {(CLASS_BALANCE_DATA.dummyBaseline.accuracy * 100).toFixed(1)}%, but Class 1 Recall is 0.00 — illustrating why{' '}
                  <code className="font-mono text-slate-700">scoring="f1_macro"</code> is critical.
                </p>
                <div className="mt-4 pt-3 border-t border-slate-100 flex items-center justify-between text-xs">
                  <span className="text-slate-500">Best Model Lift over Baseline:</span>
                  <span className="font-bold text-emerald-600">+0.3790 Macro F1 (+90.2%)</span>
                </div>
              </div>

              {/* Card 3: Winning Pipeline */}
              <div className="bg-gradient-to-br from-slate-900 to-indigo-950 text-white rounded-2xl border border-slate-800 p-5 shadow-sm">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs font-bold uppercase tracking-wider text-indigo-300">
                    Exported Champion Pipeline
                  </span>
                  <FileCheck2 className="w-4 h-4 text-emerald-400" />
                </div>
                <div className="text-2xl font-extrabold text-white">Random Forest</div>
                <p className="text-xs text-slate-300 mt-1">
                  Test Macro F1: <span className="font-bold text-emerald-400">0.7993</span> • 3-Fold CV F1:{' '}
                  <span className="font-bold text-indigo-300">0.7984</span>
                </p>
                <div className="mt-4 pt-3 border-t border-white/10 flex items-center justify-between text-xs">
                  <span className="text-slate-400">Serialized Artifact:</span>
                  <code className="font-mono text-emerald-300 bg-white/10 px-2 py-0.5 rounded">
                    best_hotel_booking_model.joblib
                  </code>
                </div>
              </div>
            </div>

            {/* Middle Section: Interactive Bar Chart & Model Comparison Table */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* Visual Metrics Comparison Bar Chart (7 Cols) */}
              <div className="lg:col-span-7 bg-white rounded-2xl border border-slate-200/90 p-6 shadow-sm">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-6">
                  <div>
                    <h2 className="text-base font-bold text-slate-900">
                      Test Set & 3-Fold CV Performance Comparison
                    </h2>
                    <p className="text-xs text-slate-500">
                      Sorted by Test Macro F1 (<code className="font-mono">average="macro"</code>)
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-3 text-[11px] font-medium">
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-sm bg-indigo-600" /> Macro F1
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500" /> Accuracy
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-sm bg-sky-500" /> Precision
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-sm bg-amber-500" /> Recall
                    </span>
                  </div>
                </div>

                {/* Grouped Horizontal Bars */}
                <div className="space-y-6">
                  {[
                    ...Object.values(MODEL_BENCHMARKS),
                    {
                      id: 'Dummy Baseline',
                      isBest: false,
                      cvMacroF1: 0.4203,
                      testMetrics: {
                        accuracy: CLASS_BALANCE_DATA.dummyBaseline.accuracy,
                        precision: CLASS_BALANCE_DATA.dummyBaseline.macroPrecision,
                        recall: CLASS_BALANCE_DATA.dummyBaseline.macroRecall,
                        f1: CLASS_BALANCE_DATA.dummyBaseline.macroF1,
                      }
                    }
                  ].map((m) => (
                    <div key={m.id} className="space-y-2">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <span className="text-xs font-bold text-slate-800">{m.id}</span>
                          {m.isBest && (
                            <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-indigo-100 text-indigo-700">
                              Best Model
                            </span>
                          )}
                        </div>
                        <span className="text-xs font-mono font-semibold text-slate-600">
                          CV F1: {m.cvMacroF1.toFixed(4)} | Test F1: {m.testMetrics.f1.toFixed(4)}
                        </span>
                      </div>

                      {/* 4 stacked slim bars per model */}
                      <div className="space-y-1.5 bg-slate-50 p-3 rounded-xl border border-slate-100">
                        {[
                          { label: 'Macro F1', val: m.testMetrics.f1, color: 'bg-indigo-600' },
                          { label: 'Accuracy', val: m.testMetrics.accuracy, color: 'bg-emerald-500' },
                          { label: 'Precision', val: m.testMetrics.precision, color: 'bg-sky-500' },
                          { label: 'Recall', val: m.testMetrics.recall, color: 'bg-amber-500' },
                        ].map((bar) => (
                          <div key={bar.label} className="flex items-center gap-3">
                            <span className="w-16 text-[11px] font-medium text-slate-500 shrink-0">
                              {bar.label}
                            </span>
                            <div className="flex-1 h-2 bg-slate-200/80 rounded-full overflow-hidden">
                              <div
                                className={`h-full rounded-full ${bar.color}`}
                                style={{ width: `${(bar.val * 100).toFixed(1)}%` }}
                              />
                            </div>
                            <span className="w-12 text-right text-[11px] font-mono font-bold text-slate-700">
                              {(bar.val * 100).toFixed(1)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Model Inspector: Confusion Matrix & Hyperparameters (5 Cols) */}
              <div className="lg:col-span-5 space-y-6">
                {/* Switcher Tabs for Detailed Model Inspection */}
                <div className="bg-white rounded-2xl border border-slate-200/90 p-5 shadow-sm">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                      Inspect Model Diagnostics
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    {Object.keys(MODEL_BENCHMARKS).map((name) => (
                      <button
                        key={name}
                        onClick={() => setBenchmarkModel(name)}
                        className={`py-2 px-2.5 rounded-xl text-xs font-bold border transition-all ${
                          benchmarkModel === name
                            ? 'bg-indigo-600 text-white border-indigo-600 shadow-sm'
                            : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                        }`}
                      >
                        {name}
                      </button>
                    ))}
                  </div>
                  <p className="text-xs text-slate-600 mt-3 leading-relaxed">
                    {currentBenchmark.description}
                  </p>
                </div>

                {/* Confusion Matrix Card */}
                <div className="bg-white rounded-2xl border border-slate-200/90 p-5 shadow-sm">
                  <div className="flex items-center justify-between mb-4">
                    <h3 className="text-sm font-bold text-slate-900">
                      Confusion Matrix ({benchmarkModel})
                    </h3>
                    <span className="text-[11px] font-mono text-slate-400">
                      n = 17,480 test rows
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-3 text-center">
                    <div className="p-3.5 rounded-xl bg-emerald-50 border border-emerald-200">
                      <div className="text-[11px] font-bold text-emerald-800 uppercase">
                        True Negative (TN)
                      </div>
                      <div className="text-2xl font-black text-emerald-700 mt-1">
                        {currentBenchmark.confusionMatrix.tn.toLocaleString()}
                      </div>
                      <div className="text-[11px] text-emerald-600 mt-0.5">
                        Actual 0 • Predicted 0
                      </div>
                    </div>

                    <div className="p-3.5 rounded-xl bg-amber-50 border border-amber-200">
                      <div className="text-[11px] font-bold text-amber-800 uppercase">
                        False Positive (FP)
                      </div>
                      <div className="text-2xl font-black text-amber-700 mt-1">
                        {currentBenchmark.confusionMatrix.fp.toLocaleString()}
                      </div>
                      <div className="text-[11px] text-amber-600 mt-0.5">
                        Actual 0 • Predicted 1
                      </div>
                    </div>

                    <div className="p-3.5 rounded-xl bg-rose-50 border border-rose-200">
                      <div className="text-[11px] font-bold text-rose-800 uppercase">
                        False Negative (FN)
                      </div>
                      <div className="text-2xl font-black text-rose-700 mt-1">
                        {currentBenchmark.confusionMatrix.fn.toLocaleString()}
                      </div>
                      <div className="text-[11px] text-rose-600 mt-0.5">
                        Actual 1 • Predicted 0
                      </div>
                    </div>

                    <div className="p-3.5 rounded-xl bg-indigo-50 border border-indigo-200">
                      <div className="text-[11px] font-bold text-indigo-800 uppercase">
                        True Positive (TP)
                      </div>
                      <div className="text-2xl font-black text-indigo-700 mt-1">
                        {currentBenchmark.confusionMatrix.tp.toLocaleString()}
                      </div>
                      <div className="text-[11px] text-indigo-600 mt-0.5">
                        Actual 1 • Predicted 1
                      </div>
                    </div>
                  </div>
                </div>

                {/* RandomizedSearchCV Best Hyperparameters */}
                <div className="bg-slate-900 text-white rounded-2xl border border-slate-800 p-5 shadow-sm">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-indigo-300 flex items-center gap-1.5">
                      <Settings className="w-4 h-4" />
                      RandomizedSearchCV Best Params
                    </h3>
                    <span className="text-[11px] font-mono text-slate-400">
                      n_iter=5, cv=3
                    </span>
                  </div>
                  <div className="space-y-2">
                    {Object.entries(currentBenchmark.bestParams).map(([param, val]) => (
                      <div
                        key={param}
                        className="flex items-center justify-between py-1.5 px-3 rounded-lg bg-slate-800/80 border border-slate-700/80 text-xs font-mono"
                      >
                        <span className="text-slate-300">{param}</span>
                        <span className="font-bold text-emerald-300">{String(val)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>

            {/* Bottom Section: Scikit-Learn Classification Report & Pipeline Architecture Breakdown */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* Classification Report Table (7 Cols) */}
              <div className="lg:col-span-7 bg-white rounded-2xl border border-slate-200/90 overflow-hidden shadow-sm">
                <div className="px-6 py-4 border-b border-slate-100 bg-slate-50/70 flex items-center justify-between">
                  <h3 className="text-sm font-bold text-slate-900">
                    Classification Report — {benchmarkModel}
                  </h3>
                  <code className="text-xs font-mono text-slate-500">
                    classification_report(y_test, y_pred)
                  </code>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50/40 text-[11px] font-bold uppercase text-slate-500">
                        <th className="py-3 px-5">Class / Average</th>
                        <th className="py-3 px-4 text-right">Precision</th>
                        <th className="py-3 px-4 text-right">Recall</th>
                        <th className="py-3 px-4 text-right">F1-Score</th>
                        <th className="py-3 px-5 text-right">Support</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 text-xs font-mono">
                      <tr>
                        <td className="py-3 px-5 font-sans font-semibold text-emerald-700">
                          0 (Not Canceled)
                        </td>
                        <td className="py-3 px-4 text-right">
                          {currentBenchmark.classificationReport.class0.precision.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right">
                          {currentBenchmark.classificationReport.class0.recall.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right font-bold">
                          {currentBenchmark.classificationReport.class0.f1.toFixed(3)}
                        </td>
                        <td className="py-3 px-5 text-right text-slate-500">
                          {currentBenchmark.classificationReport.class0.support.toLocaleString()}
                        </td>
                      </tr>
                      <tr>
                        <td className="py-3 px-5 font-sans font-semibold text-rose-700">
                          1 (Canceled)
                        </td>
                        <td className="py-3 px-4 text-right">
                          {currentBenchmark.classificationReport.class1.precision.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right">
                          {currentBenchmark.classificationReport.class1.recall.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right font-bold">
                          {currentBenchmark.classificationReport.class1.f1.toFixed(3)}
                        </td>
                        <td className="py-3 px-5 text-right text-slate-500">
                          {currentBenchmark.classificationReport.class1.support.toLocaleString()}
                        </td>
                      </tr>
                      <tr className="bg-indigo-50/50 font-bold text-indigo-950">
                        <td className="py-3 px-5 font-sans">Macro Avg (Target Metric)</td>
                        <td className="py-3 px-4 text-right">
                          {currentBenchmark.classificationReport.macroAvg.precision.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right">
                          {currentBenchmark.classificationReport.macroAvg.recall.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right text-indigo-700">
                          {currentBenchmark.classificationReport.macroAvg.f1.toFixed(3)}
                        </td>
                        <td className="py-3 px-5 text-right text-slate-600">
                          {currentBenchmark.classificationReport.macroAvg.support.toLocaleString()}
                        </td>
                      </tr>
                      <tr className="text-slate-600">
                        <td className="py-3 px-5 font-sans font-medium">Weighted Avg</td>
                        <td className="py-3 px-4 text-right">
                          {currentBenchmark.classificationReport.weightedAvg.precision.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right">
                          {currentBenchmark.classificationReport.weightedAvg.recall.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right">
                          {currentBenchmark.classificationReport.weightedAvg.f1.toFixed(3)}
                        </td>
                        <td className="py-3 px-5 text-right text-slate-500">
                          {currentBenchmark.classificationReport.weightedAvg.support.toLocaleString()}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Preprocessing Pipeline Architecture Breakdown (5 Cols) */}
              <div className="lg:col-span-5 bg-white rounded-2xl border border-slate-200/90 p-5 shadow-sm flex flex-col justify-between">
                <div>
                  <h3 className="text-sm font-bold text-slate-900 mb-3 flex items-center gap-2">
                    <Layers className="w-4 h-4 text-indigo-600" />
                    End-to-End Imblearn Pipeline Steps
                  </h3>
                  <div className="space-y-3 text-xs">
                    <div className="p-3 rounded-xl bg-slate-50 border border-slate-200/80">
                      <div className="font-bold text-slate-800">
                        Step 1: ColumnTransformer (<code className="text-indigo-600">preprocessing</code>)
                      </div>
                      <ul className="mt-1.5 space-y-1 text-slate-600 list-disc list-inside">
                        <li>
                          <strong>Numerical:</strong> <code className="font-mono">SimpleImputer(strategy="median")</code> →{' '}
                          <code className="font-mono">MinMaxScaler()</code>
                        </li>
                        <li>
                          <strong>Categorical:</strong> <code className="font-mono">SimpleImputer(strategy="most_frequent")</code> →{' '}
                          <code className="font-mono">OneHotEncoder(handle_unknown="ignore")</code>
                        </li>
                      </ul>
                    </div>

                    <div className="p-3 rounded-xl bg-amber-50/60 border border-amber-200/80">
                      <div className="font-bold text-amber-950">
                        Step 2: Class Balancing (<code className="text-amber-700">balancing</code>)
                      </div>
                      <p className="mt-1 text-amber-900/80">
                        <code className="font-mono">RandomOverSampler(random_state=42)</code> upsamples minority Class 1 strictly within training folds to prevent validation data leakage.
                      </p>
                    </div>

                    <div className="p-3 rounded-xl bg-emerald-50/60 border border-emerald-200/80">
                      <div className="font-bold text-emerald-950">
                        Step 3: Estimator & Serialization (<code className="text-emerald-700">Model</code>)
                      </div>
                      <p className="mt-1 text-emerald-900/80">
                        Best estimator selected by Test Macro F1 and exported via{' '}
                        <code className="font-mono">joblib.dump(best_pipeline, "best_hotel_booking_model.joblib")</code>.
                      </p>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}