# Engineering handbook: development workflow

Fictional Northstar Works engineering guidance for this demo portal.

## Local setup

Each repository should document its supported Python version, dependency setup, test command, and local service requirements. Use a virtual environment for Python projects and keep generated environments out of version control. Ask the owning team if a setup step fails after following the repository guide.

## Changes and review

Keep a pull request focused on one behavior or closely related change. Describe the problem, the chosen approach, and how the change was checked. Include tests for new behavior and update documentation when commands, API behavior, or configuration changes.

Reviewers should check correctness, readability, error handling, compatibility, and test coverage. Authors should respond to review comments in the pull request and resolve discussion threads when the concern has been addressed.

## Continuous integration

The required CI checks are linting, unit tests, and any repository-specific integration checks. A failed check should be investigated before merge. If a failure is unrelated to the change, link the failing job and explain the evidence in the pull request.

## Release notes

User-visible changes and operational changes should be summarized in the release notes. Include migration steps when a change affects stored data or configuration. The service owner coordinates release timing for changes with dependent teams.

## Getting help

Ask in the engineering help channel with the repository, the command you ran, and the relevant error message. Avoid posting credentials, customer data, or unrelated logs.
