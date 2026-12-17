# Unused account-management tools — 17 December 2026

The final runtime removes login/passwd for CVE-2026-150246 after build-time account creation and dependency installation. Reviewed runtime entrypoints do not invoke these tools. APT removal is bounded to login/passwd and their unused adduser/dirmngr/gnupg dependents; any other removal fails the build. No autoremove is used. base-passwd, /etc/passwd, /etc/group and dpkg inventory remain.

A local proof image built from the exact deployed immutable artifact passed actual removal, clean dpkg audit, byte-identical identity files and original runtime-user checks. Observed removed packages: login, passwd. Runtime user: 0.

Application source/dependency locks, Spring versions, Jenkins agent selection and existing test gates are unchanged. Full source build, deployment and final security scan remain required Jenkins/DEV release gates; this note does not claim those later gates have already passed.
