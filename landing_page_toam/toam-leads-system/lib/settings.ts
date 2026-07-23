import { pool } from "./db";
import { config } from "./config";

export interface RiskThresholds {
  score_green_min: number;
  score_yellow_min: number;
}

async function getSetting<T>(key: string, fallback: T): Promise<T> {
  const result = await pool.query<{ value: T }>(`select value from system_settings where key = $1`, [key]);
  return result.rows[0]?.value ?? fallback;
}

async function setSetting(key: string, value: unknown): Promise<void> {
  await pool.query(
    `insert into system_settings (key, value, updated_at) values ($1, $2, now())
     on conflict (key) do update set value = excluded.value, updated_at = now()`,
    [key, JSON.stringify(value)]
  );
}

export async function getStaffNotificationEmails(): Promise<string[]> {
  const stored = await getSetting<string[]>("staff_notification_emails", []);
  // DB is the source of truth once seeded; env var only matters if the
  // settings row is still empty (fresh install before an admin sets it up).
  return stored.length > 0 ? stored : config.staffNotificationEmails;
}

export async function setStaffNotificationEmails(emails: string[]): Promise<void> {
  await setSetting("staff_notification_emails", emails);
}

export async function getRiskThresholds(): Promise<RiskThresholds> {
  return getSetting<RiskThresholds>("risk_thresholds", { score_green_min: 53, score_yellow_min: 16 });
}

export async function setRiskThresholds(thresholds: RiskThresholds): Promise<void> {
  await setSetting("risk_thresholds", thresholds);
}

export async function getRateLimitMaxPerHour(): Promise<number> {
  return getSetting<number>("rate_limit_max_per_hour", config.rateLimitMaxPerHour);
}

export async function setRateLimitMaxPerHour(value: number): Promise<void> {
  await setSetting("rate_limit_max_per_hour", value);
}

export async function getDnbOutageThresholdHours(): Promise<number> {
  return getSetting<number>("dnb_outage_threshold_hours", config.dnbOutageThresholdHours);
}

export async function setDnbOutageThresholdHours(value: number): Promise<void> {
  await setSetting("dnb_outage_threshold_hours", value);
}
