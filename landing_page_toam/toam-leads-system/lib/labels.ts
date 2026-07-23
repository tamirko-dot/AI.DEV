// Hebrew display labels for form enum values — shared between the form UI and
// email templates so the two never drift out of sync with each other.

export const businessSectorLabels: Record<string, string> = {
  import: "ייבוא",
  real_estate: "נדל\"ן",
  industry: "תעשייה",
  commerce: "מסחר",
  other: "אחר",
};

export const financingTypeLabels: Record<string, string> = {
  import_financing: "מימון ייבוא",
  real_estate_credit: "אשראי נדל\"ן",
  business_credit: "אשראי עסקי",
  factoring: "פקטורינג",
  other: "אחר",
};

export const requestedAmountRangeLabels: Record<string, string> = {
  up_to_500k: "עד 500K ₪",
  "500k_2m": "500K–2M ₪",
  "2m_10m": "2–10M ₪",
  over_10m: "מעל 10M ₪",
};

export const companyAgeRangeLabels: Record<string, string> = {
  up_to_2y: "עד שנתיים",
  "2_5y": "2–5 שנים",
  "5_10y": "5–10 שנים",
  over_10y: "מעל 10 שנים",
};

export const annualRevenueRangeLabels: Record<string, string> = {
  up_to_5m: "עד 5M ₪",
  "5_20m": "5–20M ₪",
  "20_100m": "20–100M ₪",
  over_100m: "מעל 100M ₪",
};

export const urgencyLabels: Record<string, string> = {
  immediate: "מיידי",
  up_to_1_month: "עד חודש",
  up_to_3_months: "עד 3 חודשים",
  initial_review: "בבדיקה ראשונית",
};

export function label(map: Record<string, string>, key: string | null | undefined): string {
  if (!key) return "—";
  return map[key] ?? key;
}
