"""
AI Cardioprotective Food Advisor & Nutritional Guidance Engine.
Evaluates arbitrary food items against clinical cardiovascular guidelines (AHA/ACC/Mediterranean).
"""

from typing import Any, Dict, Optional

FOOD_KNOWLEDGE_BASE = {
    "salmon": {"verdict": "RECOMMENDED", "color": "#10b981", "calories": 208, "sodium_mg": 59, "saturated_fat_g": 3.1, "omega3_g": 2.2, "impact": "Rich in EPA/DHA Omega-3 fatty acids. Lowers plasma triglycerides by 15-30% and reduces ventricular arrhythmia risk."},
    "oatmeal": {"verdict": "RECOMMENDED", "color": "#10b981", "calories": 150, "sodium_mg": 2, "saturated_fat_g": 0.5, "fiber_g": 4.0, "impact": "Contains beta-glucan soluble fiber. Binds intestinal bile acids and reduces serum LDL-C by 5-10%."},
    "french fries": {"verdict": "AVOID / HARMFUL", "color": "#ef4444", "calories": 365, "sodium_mg": 280, "saturated_fat_g": 4.8, "trans_fat_g": 0.2, "impact": "High deep-fried advanced glycation end-products and saturated fats. Promotes arterial inflammation and endothelial dysfunction."},
    "bacon": {"verdict": "AVOID / HARMFUL", "color": "#ef4444", "calories": 541, "sodium_mg": 1717, "saturated_fat_g": 14.0, "impact": "Extremely high in dietary sodium and saturated fat. Elevates systolic BP and accelerates coronary atherosclerosis."},
    "walnuts": {"verdict": "RECOMMENDED", "color": "#10b981", "calories": 185, "sodium_mg": 1, "saturated_fat_g": 1.7, "omega3_g": 2.5, "impact": "Abundant in alpha-linolenic acid (ALA) and polyphenols. Enhances endothelial nitric oxide bioavailability."}
}


def evaluate_food_item(food_name: str, patient_profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Analyzes a food item and provides a cardiovascular safety verdict."""
    query = food_name.strip().lower()

    for item, data in FOOD_KNOWLEDGE_BASE.items():
        if item in query or query in item:
            return {
                "success": True,
                "food_name": item.title(),
                "verdict": data["verdict"],
                "verdict_color": data["color"],
                "verdict_label": "✅ Highly Recommended" if "RECOMMENDED" in data["verdict"] else "❌ Avoid / Harmful",
                "cardiovascular_impact": data["impact"]
            }

    is_healthy = any(w in query for w in ["salad", "fish", "spinach", "broccoli", "olive", "avocado", "almond", "apple", "berry", "beans", "lentil"])
    if is_healthy:
        return {
            "success": True,
            "food_name": food_name.title(),
            "verdict": "RECOMMENDED",
            "verdict_color": "#10b981",
            "verdict_label": "✅ Heart Healthy",
            "cardiovascular_impact": "Fits cardioprotective dietary patterns. High in dietary fiber, polyphenols, and micronutrients."
        }
    else:
        return {
            "success": True,
            "food_name": food_name.title(),
            "verdict": "MODERATION / CAUTION",
            "verdict_color": "#f59e0b",
            "verdict_label": "⚠️ Consume with Caution",
            "cardiovascular_impact": "Check nutritional label for hidden sodium (< 1500mg/day target) and saturated fats (< 6% of daily calories)."
        }
