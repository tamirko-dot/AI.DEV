import { z } from "zod";

// Mirrors spec §3 field-by-field. Server-side is authoritative; the client form
// re-implements the same rules for instant feedback, but this is what's enforced.
export const leadSubmissionSchema = z.object({
  // Contact person
  contactFullName: z.string().trim().min(2).max(50),
  contactPhone: z
    .string()
    .trim()
    .regex(/^05\d-?\d{7}$/, "מספר טלפון נייד לא תקין"),
  contactEmail: z.string().trim().email(),
  contactRole: z.string().trim().max(100).optional().or(z.literal("")),

  // Company details
  companyName: z.string().trim().min(1).max(200),
  registrationNumber: z.string().trim().regex(/^\d{9}$/, "מספר ח.פ. חייב להיות 9 ספרות"),
  businessSector: z.enum(["import", "real_estate", "industry", "commerce", "other"]),
  companyAgeRange: z.string().trim().optional().or(z.literal("")),
  annualRevenueRange: z.string().trim().optional().or(z.literal("")),

  // Credit request
  financingType: z.enum([
    "import_financing",
    "real_estate_credit",
    "business_credit",
    "factoring",
    "other",
  ]),
  requestedAmountRange: z.string().trim().min(1),
  financingPurpose: z.string().trim().max(500).optional().or(z.literal("")),
  urgency: z.string().trim().optional().or(z.literal("")),

  // Consent (spec §3: mandatory checkbox)
  consentAccepted: z.literal(true, {
    error: "יש לאשר את תנאי השימוש ומדיניות הפרטיות",
  }),

  // Anti-spam
  turnstileToken: z.string().min(1, "אימות אנטי-ספאם חסר"),
  // Honeypot — deliberately NOT constrained here. A filled value must route into
  // the "persist as spam, respond as if successful" path in the route handler,
  // not surface as a generic validation error.
  website: z.string().optional().or(z.literal("")),

  // Attribution (all optional — absent on direct traffic)
  utm: z
    .object({
      source: z.string().optional(),
      medium: z.string().optional(),
      campaign: z.string().optional(),
      term: z.string().optional(),
      content: z.string().optional(),
    })
    .partial()
    .optional(),
  referrerUrl: z.string().optional(),
});

export type LeadSubmission = z.infer<typeof leadSubmissionSchema>;
