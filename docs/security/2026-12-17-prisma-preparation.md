# Prisma remediation candidates — December 17, 2026

Prepared locally against `2c71ebac329ac5cb65d37ff25836eea75ca42716` on `codex/prisma-remediation-20261217`. Nothing has been pushed, published or deployed.

Changed runtime/build files:

- `requirements.txt`

Candidate package targets for this project:

- requests → 2.34.2

Validation: all eleven classic Python requirements resolutions passed; ChemExpo and GenRA uv locks were regenerated and checked offline with unrelated packages/Git pins preserved. Parent effective POM confirms Log4j2.25.5, Spring6.2.19 and Boot3.5.16. GenRA UI retains all unrelated locked bindings/security overrides; frozen-lock validation and eight actual help-option sanitizer checks passed. Local AMOS image passed all12existing regressions and UID10001/installer-absence checks. Local nginx passed configuration and real HTTP startup as its non-root user. Only the checks applicable to this project should be considered its direct validation.

Remaining release gates: the existing project-specific Jenkins gates, native/scientific comparisons, DEV readiness and new immutable-image scans. No existing Jenkins gate, agent policy, chemistry/model pin or Spring version was changed. The prepared OpenVEX review applies only to the current Prisma artifacts, not to future rebuilt candidate digests.
