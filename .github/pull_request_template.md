<!--
Pull request description for the Docwize fork of any-llm-go.

Fill every section; one line is enough. One person who is not the author approves
the change. This repository is public: no customer data, internal links or keys.
-->

## What this changes

<!-- TL;DR in one or two sentences: what behaviour is different after this merge? -->

## Linked request

<!--
The issue here, or the upstream pull request this brings in. For a private
request write only its number. Use "Refs #", not "Closes #": the issue stays
open until the release is verified.
-->

- Refs #

## Change classification

<!-- Tick one and give the importance. High or Critical: the owner of the library approves it too. -->

- [ ] **Standard** — low-risk, repeatable change with an established procedure
- [ ] **Normal** — planned change that needs its own review and approval
- [ ] **Emergency** — urgent fix to restore service or stop an active security issue

Importance (Low / Medium / High / Critical):

<!-- Emergency only: add why it could not wait, and who reviews it by the next business day. -->

## Security considerations

<!-- Tick every item this change touches and explain each one below, or tick the last box. ISO/IEC 27001 A.8.26. -->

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
Which tag will carry this, and does it break a caller? After the release, name
the product that takes the tag and what was checked there. A caller rolls back by
pinning the previous tag; say so if that is not enough.
-->

- [ ] No breaking change, or it is described above
- Tag:
