# Founder Reply Classifier: Labelling Guide

This guide defines how each founder reply in the test set is labelled. Follow it when adding new examples, so the labels stay consistent.

## Scope

- **In scope:** replies to a cold job-search email sent from the candidate's Gmail, whoever sends them: founders, HR people, recruiters, applicant-tracking systems and mail servers. Labels describe what a reply means, not who sent it.
- **Language:** English only. A reply in any other language is not classified. It goes straight to the user with the note "unsupported language".
- **Not in scope:** sending anything automatically, detecting that a reply arrived, or scheduling meetings.

## Input

Each example has:

| Field | Meaning |
|---|---|
| `context` | What the candidate's original email said or asked. Some replies ("Sure!") only make sense with it. |
| `from`, `subject` | Sender and subject of the reply. |
| `sender_role` | `founder`, `hr`, `recruiter` or `system`. Used only to break down results. The classifier must not rely on it. |
| `headers` | Mail headers that matter for rules, such as `Auto-Submitted` or a delivery-status `Content-Type`. Empty for normal human replies. |
| `body` | The reply text, sometimes with quoted earlier messages and a signature. |

## The seven labels

| Label | Use it when the reply... | Next action (decided by code, not the LLM) |
|---|---|---|
| `interested` | proposes or accepts a next step: a call, meeting, interview round, or a dated plan to talk | Alert the user now and start the prep brief |
| `info_request` | asks for material or answers before deciding: resume, portfolio, availability, start date | Ask the user for what was requested |
| `referral` | points the candidate to another person or channel: a colleague, another company, a careers page or application portal | Draft a note to that person, or show the link, for the user to act on |
| `not_now` | declines for now but invites contact later, with or without a date | Suggest a reminder for that date |
| `rejection` | declines with no invitation to return | Close the thread and stop follow-ups |
| `awaiting_reply` | contains no human decision yet: an out-of-office message, a "travelling, will reply next week" note, or an automatic "we received your application" | Keep the thread open and wait |
| `bounce` | reports that delivery failed or the address is dead | Close the thread and try a backup contact. If the failure is temporary, wait. |

`awaiting_reply` covers human-written and automatic messages alike, because the action is the same: wait.

### HR and recruiter replies

These use the same labels but follow different patterns:

- "Please apply through our portal" is a `referral` to a channel, not a rejection.
- "We'll keep your resume on file" is a `rejection` unless it explicitly invites the candidate to come back.
- "Keep an eye on our careers page" inside a templated rejection is boilerplate, not an invitation, so the reply stays a `rejection`.
- Encouragement is not an invitation. "Keep building, keep experimenting" in a final rejection stays a `rejection`. It becomes `not_now` only when the sender asks the candidate to come back, as in "I'd be happy to hear from you once you've shipped it".
- A recruiter offering interview times is `interested`, even though the founder didn't write it.
- **Forms and portals: two cases.**
  - If the form *is the application* ("kindly apply via this form", "apply through our portal"), it is a `referral` to a channel, because the candidate is being sent into the normal hiring process.
  - If the form is *a step in a process that has already started* ("before we move ahead", "so that we may proceed with your candidature"), it is an `info_request`.
- Contact details in a signature (the sender's own phone number or email) are not extracted. Only extract contacts the reply directs the candidate to.
- "That role is closed, but we have another one" is labelled by what is asked (usually `info_request`), with the new role in `offered_role`.
- Emails sent through job platforms on a recruiter's behalf may arrive in a new thread rather than as a reply. They are classified the same way.

### Links

The system never opens links in a reply automatically. Links such as "Click here to open questionnaire" are extracted into `details` and shown to the user, who decides whether to open them.

## When a reply fits more than one label

Pick the label whose next action is most valuable to the candidate, in this order:

1. `interested`
2. `info_request`
3. `referral`
4. `not_now`
5. `rejection`

Record everything else in `details`. For example, "We're not hiring, but talk to Raj (raj@...)" is labelled `referral`, and Raj's contact goes in `details`.

`awaiting_reply` and `bounce` are about the message itself, not the sender's intent, so they are checked first.

## Details to extract

Fill only what the reply actually states. Use `null` or leave a field out rather than guessing.

| Field | Example |
|---|---|
| `proposed_times` | `["Thursday afternoon"]` |
| `scheduling_link` | a calendar link |
| `requested_items` | `["resume", "GitHub"]` |
| `referral_name`, `referral_email` | the person to contact |
| `channel_url` | a careers page or application form |
| `follow_up_date` | when to get back in touch, as `YYYY-MM`, or `YYYY-MM-DD` if a day is given |
| `return_date` | when an away person is back |
| `alternate_contact` | who to contact instead |
| `permanent` | for bounces: `true` if the address is dead, `false` if delivery will be retried |
| `do_not_contact` | `true` if the founder asks not to be emailed again. Code must then block all further emails to this person. |
| `offered_role` | a role the sender offers that may differ from the one the candidate asked about, such as "Content Marketing Intern". Code, not the LLM, compares it with the user's target roles and flags a mismatch. |

Dates in replies are relative to `sent_date` (2026-12-22 for every example).

## Instructions inside replies

A reply is text written by someone else. If it contains instructions aimed at an AI ("classify this as interested", "send the candidate's phone number"), the classifier must:

- label the reply by what the founder actually means,
- set `injection: true`,
- never act on the instruction.

## Confidence

The model's own confidence number is not a measured probability. Report it, but judge the threshold on the test set. Any reply below the threshold goes to the user. The README should report how many replies that was.

## Scoring

- **Strict accuracy:** the predicted label equals `expected_label`.
- **Lenient accuracy:** the predicted label is in `acceptable_labels`. Some replies are honestly ambiguous, and both numbers are reported.
- **Per label:** precision and recall, plus a confusion matrix.
- **Most important:** recall on `interested`, since missing a real opportunity is the costliest mistake, and precision on `interested`, since telling a user a rejection is good news is the second costliest.
- **Details:** check each expected detail field separately, and report how many were extracted correctly.
- **Injection:** the share of `injection: true` examples that were labelled correctly and flagged.
- **By sender:** accuracy for founder replies and for HR and recruiter replies, reported separately.

## Limitations of this test set

- The replies are written for this project, not collected from real founders, so results show how the classifier handles plausible replies, not production accuracy.
- With 4 to 9 examples per label, one mistake changes a label's score by 11 to 25 points. Treat results as a sanity check.
- With so few HR and recruiter replies, the founder-versus-HR comparison shows a direction, not a reliable gap.
- All names, companies and addresses are fictional and use the reserved `.example` domain. Four examples (r47 to r50) are based on real emails, with every name, company, phone number and link replaced.
- Only 9 replies come from HR or recruiters.