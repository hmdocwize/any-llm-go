<!--
Pull request description for this fork.

Fill every section; one line is enough. A maintainer who is not the author
approves the change. This repository is public: no keys, customer data or
private links.
-->

## What this changes

<!-- TL;DR in one or two sentences: what behaviour is different after this merge? -->

## Linked request

<!--
The issue here, or the upstream pull request this brings in. Use "Refs #", not
"Closes #": the issue stays open until the release is verified.
-->

- Refs #

## Change classification

<!-- Tick one and give the importance. -->

- [ ] **Standard** — low-risk, repeatable change with an established procedure
- [ ] **Normal** — planned change that needs its own review and approval
- [ ] **Emergency** — urgent fix to restore service or stop an active security issue

Importance (Low / Medium / High / Critical):

<!-- Emergency only: add why it could not wait, and who reviews it right after the release. -->

## Security considerations

<!-- Tick every item this change touches and explain each one below, or tick the last box. -->

- [ ] **Data exposure** — changes what is sent to a provider, returned, or logged
- [ ] **Secrets** — changes how an API key or token is read, stored, or sent
- [ ] **Dependency** — adds or upgrades a module, or a GitHub Action
- [ ] **Network** — adds or changes an endpoint, or how TLS and redirects are handled
- [ ] **Nothing above applies** — reviewed the list; this change has no security impact

**Explanation for each ticked item:**

## Testing

<!-- Name what proves this works. A CI job name is fine; so is pasted output. -->

- [ ] `make lint` and `make test-unit` pass
- [ ] Integration tests run — say against which provider
- [ ] Documentation updated, when the public API changes

## Release and rollback

<!--
Which tag will carry this, and does it break a caller? After the release, say
what was checked with the new tag. A caller rolls back by pinning the previous
tag; say so if that is not enough.
-->

- [ ] No breaking change, or it is described above
- Tag:
