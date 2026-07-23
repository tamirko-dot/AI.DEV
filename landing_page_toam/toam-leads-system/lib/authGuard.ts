import "server-only";
import { redirect } from "next/navigation";
import { NextResponse } from "next/server";
import { getCurrentUser, type AuthUser } from "./auth";

/** The real, DB-backed check — called from every admin PAGE, not just proxy.ts. */
export async function requireUser(): Promise<AuthUser> {
  const user = await getCurrentUser();
  if (!user) redirect("/admin/login");
  return user;
}

export async function requireAdmin(): Promise<AuthUser> {
  const user = await requireUser();
  if (user.role !== "admin") redirect("/admin");
  return user;
}

/**
 * API/Route Handler variant — a redirect() is the right failure mode for a
 * page navigation, but not for a JSON endpoint: confirmed via curl that an
 * unauthorized request to /api/admin/export-full got a 307 to /admin with an
 * empty body instead of a clean 401/403. No data leaked either way (security
 * was never at risk), but a script/automation hitting these endpoints
 * deserves a real status code, not a redirect to a page it can't render.
 */
export async function requireUserApi(): Promise<{ user: AuthUser } | { error: NextResponse }> {
  const user = await getCurrentUser();
  if (!user) return { error: NextResponse.json({ ok: false, error: "unauthorized" }, { status: 401 }) };
  return { user };
}

export async function requireAdminApi(): Promise<{ user: AuthUser } | { error: NextResponse }> {
  const result = await requireUserApi();
  if ("error" in result) return result;
  if (result.user.role !== "admin") {
    return { error: NextResponse.json({ ok: false, error: "forbidden" }, { status: 403 }) };
  }
  return result;
}
