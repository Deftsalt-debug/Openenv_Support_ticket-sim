"""Synthetic pilot v1. Each pair stays together. Labels are explicit, never inferred from cues.
Columns: priority, category, assigned team, decision, adjudication note, (subject, body) pairs.
"""
SCENARIOS = {
    "tenant-crossover": (
        "P0_CRITICAL", "SECURITY", "SECURITY_TEAM", "ESCALATE",
        "Reading another tenant's private files is an active confidentiality breach.",
        [("Possible data leak", "I can read a rival company's private folders from our workspace. I just opened one by accident."),
         ("Whose invoices are these?", "The download link on our invoice opens another firm's full customer list. We can still read it.")]),
    "retention-purge": (
        "P0_CRITICAL", "TECHNICAL", "ENGINEERING", "ESCALATE",
        "Active production deletion needs restoration even when its cause is unknown.",
        [("Data loss after scheduled cleanup", "The cleanup removed every live project, including current ones. Please recover our files immediately."),
         ("Empty library", "Our live workspace had 900 documents before the nightly purge. It now has zero, including in the recycle bin.")]),
    "worker-stall": (
        "P0_CRITICAL", "TECHNICAL", "ENGINEERING", "ESCALATE",
        "A complete stop in the live job system affects the entire service.",
        [("Production outage", "Our production workers are offline. No jobs are running for any customer."),
         ("Queue never drains", "Every job in every region has sat waiting since noon. The whole live service has stopped processing work.")]),
    "payout-hold": (
        "P1_HIGH", "BILLING", "BILLING_OPS", "ESCALATE",
        "Funds withheld above the Task 3 impact threshold, no technical failure asserted.",
        [("Payout blocked", "Our payout is on hold. The missing $24,000 in revenue has stopped payroll today. Please release it."),
         ("Where is the money?", "You are withholding our entire merchant settlement of $31,000 this week. Our suppliers cannot be paid.")]),
    "termination-dispute": (
        "P1_HIGH", "ACCOUNT", "ACCOUNT_MGMT", "ESCALATE",
        "An active legal threat about account closure requires intervention.",
        [("Close my account immediately", "I have requested account closure three times. I will file a lawsuit tomorrow if it stays open."),
         ("Cancellation still pending", "Your agents keep refusing to close my profile. My solicitor is initiating legal action today.")]),
    "ledger-corruption": (
        "P0_CRITICAL", "BUG_REPORT", "ENGINEERING", "ESCALATE",
        "A reproducible save defect destroys source records, not a vendor billing dispute.",
        [("New data loss bug", "Every save in the bookkeeping editor replaces all existing entries with zeros. Earlier values cannot be recovered."),
         ("Incorrect balances after save", "The editor silently overwrites each ledger with the last row whenever we save. All earlier rows are permanently gone.")]),
    "role-restoration": (
        "P1_HIGH", "ACCOUNT", "ACCOUNT_MGMT", "RESPOND",
        "A single user's work is blocked. A standard role reset is available without incident escalation.",
        [("Restore my permissions", "A colleague accidentally removed my admin role. My release is blocked today. Please send the standard restoration steps."),
         ("I can read but can't publish", "I was moved to viewer by mistake and cannot ship today. How can our owner restore my editor role?")]),
    "tax-receipt": (
        "P3_LOW", "BILLING", "BILLING_OPS", "RESPOND",
        "An ordinary request for a corrected fiscal document.",
        [("Tax receipt", "Can you include our registration number on last quarter's receipt for the accountant?"),
         ("Company number on PDF", "Where do I put our GST number so it appears on the next invoice? No rush.")]),
    "ownership-transfer": (
        "P2_MEDIUM", "ACCOUNT", "ACCOUNT_MGMT", "RESPOND",
        "Planned ownership change with the original owner available.",
        [("Ownership transfer", "Our current workspace owner is leaving next month. How does she hand the account to her successor?"),
         ("Changing the lead", "The person who created our team is retiring in June. Can she pass control to me before then?")]),
    "calendar-view": (
        "P3_LOW", "FEATURE_REQUEST", "PRODUCT", "AUTO_RESOLVE",
        "Acknowledge an optional new view. No current functionality is broken.",
        [("Feature request for schedules", "Could you add a calendar layout for upcoming tasks? The list works fine."),
         ("Dates at a glance", "I would love to see milestones arranged by month instead of scrolling a list. Just a suggestion.")]),
    "first-import": (
        "P3_LOW", "ONBOARDING", "CUSTOMER_SUCCESS", "RESPOND",
        "First-time import coaching, no failed import.",
        [("Getting started with contacts", "This is my first day here. Is there a tutorial for importing a customer list from a spreadsheet?"),
         ("Moving in", "We just joined and have names in a CSV. Where do we begin bringing them across?")]),
    "language-support": (
        "P3_LOW", "GENERAL", "TIER1_SUPPORT", "RESPOND",
        "Ask about existing assistance, without requesting a new feature.",
        [("Support languages", "Which languages can your phone staff speak on weekends?"),
         ("Question for the help desk", "Can my colleague chat with someone in Portuguese today?")]),
    "csv-encoding": (
        "P2_MEDIUM", "BUG_REPORT", "ENGINEERING", "RESPOND",
        "Export-only character substitution with intact source and workaround.",
        [("CSV export bug", "An accented name becomes question marks in the CSV export. The original is fine and the spreadsheet download works."),
         ("Invoice export shows odd letters", "The billing report displays correctly online but the downloaded CSV replaces every umlaut with a box. PDF is fine.")]),
    "training-invite": (
        "P3_LOW", "ONBOARDING", "CUSTOMER_SUCCESS", "RESPOND",
        "Participation in orientation, even if the message mentions a payment.",
        [("Onboarding workshop", "Can our new hires join the onboarding call next Tuesday? Please send the invite."),
         ("Receipt arrived, no welcome link", "The course was paid for. I only need the invitation to the introductory training for new users.")]),
    "sandbox-delay": (
        "P2_MEDIUM", "TECHNICAL", "ENGINEERING", "RESPOND",
        "Degraded test environment. Live systems are explicitly healthy.",
        [("No production outage", "The sandbox is slow during previews. Live traffic is normal and test jobs do finish."),
         ("Test environment latency", "Page previews take eight seconds in staging. Our live site is fine. Can you check the delay?")]),
    "audit-retention": (
        "P2_MEDIUM", "SECURITY", "SECURITY_TEAM", "RESPOND",
        "Routine audit policy question, no evidence of an active incident.",
        [("Security log history", "How many months of administrator activity are retained by default for an internal audit?"),
         ("Planning a review", "We are writing a policy. How far back can our auditor see sign-in records? Nothing unusual has happened.")]),
}
