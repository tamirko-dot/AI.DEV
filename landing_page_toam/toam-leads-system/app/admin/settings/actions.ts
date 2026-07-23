"use server";

import { revalidatePath } from "next/cache";
import { requireAdmin } from "@/lib/authGuard";
import { setStaffNotificationEmails, setRiskThresholds, setRateLimitMaxPerHour, setDnbOutageThresholdHours } from "@/lib/settings";
import { createUser, setUserActive, setUserRole } from "@/lib/usersAdmin";
import { pool } from "@/lib/db";

async function logSettingsChange(userId: string, metadata: Record<string, unknown>) {
  await pool.query(`insert into activity_log (lead_id, user_id, event_type, metadata) values (null, $1, 'settings_updated', $2)`, [
    userId,
    JSON.stringify(metadata),
  ]);
}

export async function updateNotificationSettings(formData: FormData) {
  const admin = await requireAdmin();
  const emailsRaw = String(formData.get("emails") ?? "");
  const emails = emailsRaw
    .split(",")
    .map((e) => e.trim())
    .filter(Boolean);
  await setStaffNotificationEmails(emails);
  await logSettingsChange(admin.id, { setting: "staff_notification_emails", emails });
  revalidatePath("/admin/settings");
}

export async function updateRiskThresholds(formData: FormData) {
  const admin = await requireAdmin();
  const scoreGreenMin = Number(formData.get("score_green_min"));
  const scoreYellowMin = Number(formData.get("score_yellow_min"));
  await setRiskThresholds({ score_green_min: scoreGreenMin, score_yellow_min: scoreYellowMin });
  await logSettingsChange(admin.id, { setting: "risk_thresholds", score_green_min: scoreGreenMin, score_yellow_min: scoreYellowMin });
  revalidatePath("/admin/settings");
}

export async function updateOperationalSettings(formData: FormData) {
  const admin = await requireAdmin();
  const rateLimitMaxPerHour = Number(formData.get("rate_limit_max_per_hour"));
  const dnbOutageThresholdHours = Number(formData.get("dnb_outage_threshold_hours"));
  await setRateLimitMaxPerHour(rateLimitMaxPerHour);
  await setDnbOutageThresholdHours(dnbOutageThresholdHours);
  await logSettingsChange(admin.id, { setting: "operational", rateLimitMaxPerHour, dnbOutageThresholdHours });
  revalidatePath("/admin/settings");
}

export async function createUserAction(formData: FormData) {
  const admin = await requireAdmin();
  const email = String(formData.get("email") ?? "").trim();
  const fullName = String(formData.get("fullName") ?? "").trim();
  const password = String(formData.get("password") ?? "");
  const role = (formData.get("role") === "admin" ? "admin" : "agent") as "admin" | "agent";

  if (!email || !fullName || password.length < 8) {
    throw new Error("invalid user creation input");
  }
  await createUser({ email, fullName, password, role });
  await pool.query(`insert into activity_log (lead_id, user_id, event_type, metadata) values (null, $1, $2, $3)`, [
    admin.id,
    "user_created",
    JSON.stringify({ email, role }),
  ]);
  revalidatePath("/admin/settings/users");
}

export async function toggleUserActiveAction(userId: string, isActive: boolean) {
  const admin = await requireAdmin();
  await setUserActive(userId, isActive);
  await pool.query(`insert into activity_log (lead_id, user_id, event_type, metadata) values (null, $1, $2, $3)`, [
    admin.id,
    "user_updated",
    JSON.stringify({ target_user_id: userId, is_active: isActive }),
  ]);
  revalidatePath("/admin/settings/users");
}

export async function changeUserRoleAction(userId: string, role: "admin" | "agent") {
  const admin = await requireAdmin();
  await setUserRole(userId, role);
  await pool.query(`insert into activity_log (lead_id, user_id, event_type, metadata) values (null, $1, $2, $3)`, [
    admin.id,
    "user_updated",
    JSON.stringify({ target_user_id: userId, role }),
  ]);
  revalidatePath("/admin/settings/users");
}
