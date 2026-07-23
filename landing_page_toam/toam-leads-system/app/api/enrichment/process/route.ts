import { NextResponse } from "next/server";
import { processDueEnrichments } from "@/lib/dnb/enrichmentService";
import { checkAndSendOutageAlert } from "@/lib/dnb/outageMonitor";
import { SoapDnbClient, MockDnbClient, type DnbClient } from "@/lib/dnb/client";
import { config } from "@/lib/config";

// Intended to be invoked by a scheduled poller (e.g. Vercel Cron) once
// hosting exists. See enrichmentService.ts for why this isn't fire-and-forget
// inside /api/leads. Protected by a shared secret (Authorization: Bearer
// <CRON_SECRET>) — without this, anyone who found the URL could repeatedly
// trigger paid D&B calls once real credentials exist. In production this
// MUST be set; in dev, leaving CRON_SECRET unset keeps local curl testing simple.
export async function POST(request: Request) {
  if (config.cronSecret) {
    const authHeader = request.headers.get("authorization");
    if (authHeader !== `Bearer ${config.cronSecret}`) {
      return NextResponse.json({ ok: false, error: "unauthorized" }, { status: 401 });
    }
  }

  const client: DnbClient =
    config.dnbClientMode === "mock"
      ? new MockDnbClient(config.dnbMockBehavior)
      : new SoapDnbClient(undefined, config.dnbUsername ? { username: config.dnbUsername, password: config.dnbPassword } : undefined);

  const result = await processDueEnrichments(client);
  const outage = await checkAndSendOutageAlert();

  return NextResponse.json({ ok: true, ...result, outageAlertSent: outage.alertSent });
}
