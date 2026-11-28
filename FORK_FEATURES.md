# 2ue account onboarding and Gemini API

## Accounts

The existing panel password and session protect every import. There is no extra login proxy. In Add account, choose JSON, RT text, or manual OAuth. JSON and TXT files are read locally into the form; credentials are not sent to third-party upload services. Batch input supports up to 100 distinct accounts and 2 MB. JSON accepts refresh_token / refreshToken in objects, arrays and nested account exports; RT text accepts one token per line. Duplicate tokens are processed once.

POST /panel/api/accounts/import accepts {"name":"prefix","format":"json|text","content":"file contents","proxy":"optional account proxy"}. Use the existing panel cookie and X-ACP-Panel: 1 header. Successful accounts are validated with agy, stored in the native per-account directory and enabled. Failed new accounts are removed; existing account names are never replaced. Responses contain account names and email, never tokens. Manual OAuth remains the original login/start and login/finish flow.

## Gemini native API

Use the service root as a Gemini-compatible base URL. Endpoints: GET /v1beta/models, POST /v1beta/models/{model}:generateContent, POST /v1beta/models/{model}:streamGenerateContent?alt=sse. Authenticate with x-goog-api-key, ?key=, or Bearer using the existing gateway key. For sub2api use a Gemini provider and the root base URL, not /v1/messages. No extra account or password is introduced.

Supports system instructions, multi-turn text/images, function declarations/calls/results, non-streaming and SSE, native error envelopes and usage metadata (estimated usage is labeled). Existing account routing, AI Studio fallback and ACP runtime are reused. ACP does not enforce temperature or max-output-token settings; this is an existing upstream transport limitation. Native media other than inline images, cachedContent, safetySettings and multiple candidates are rejected instead of silently discarded. countTokens is not advertised because the ACP channel has no authoritative token-count API.

Run python3 scripts/gemini_api_test.py, python3 scripts/account_import_test.py, python3 scripts/token_login_test.py and python3 scripts/content_test.py. Tests require no real account. Live Google authorization and inference still require valid account credentials.
