# Repository instructions

## 2ue fork maintenance

- `main` mirrors the exact commit of `upstream/main`. Never commit downstream changes or rules to `main`.
- `fork-main` is the default development and release branch. Create feature branches from it and merge them back into it.
- Preserve existing downstream behavior and local state before any upstream synchronization. Integrate upstream changes through `main` into `fork-main`.
- Publish only owner-scoped images. Release tags must match `v*-2ue.*` and point into `fork-main` history. Never publish imported upstream tags or push to upstream registries.
- GHCR publishing is enabled. Docker Hub publishing stays disabled unless repository variable `ENABLE_DOCKERHUB=true`, `DOCKERHUB_NAMESPACE` and the corresponding credentials are configured.
- Never commit accounts, refresh tokens, access tokens, passwords, runtime databases or private `.env` files.
- Account imports must validate credentials, persist in the native account store, report per-account results and never expose credentials in responses or logs.
