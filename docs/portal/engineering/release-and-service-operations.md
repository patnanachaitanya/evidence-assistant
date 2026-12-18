# Engineering guide: release and service operations

Fictional Northstar Works procedures for this demo internal portal.

## Before a release

The change owner confirms that required CI checks pass, release notes are ready, and dependent teams know about any interface or configuration changes. Database changes should be reviewed with the service owner and include a recovery plan.

## Deployment window

The service owner chooses a deployment window that gives the team time to observe the service afterward. Deploy one change set at a time when practical. Record the release version, start time, and the person coordinating the release in the team log.

## Health and monitoring

After deployment, check the service's readiness endpoint, request error rate, response latency, and relevant worker queue. Compare the readings with the team's documented service objectives and recent normal behavior.

## Pause or rollback

Pause the rollout if health checks fail or the service moves outside its documented operating range. The coordinator can return to the last known working release using the repository's deployment procedure. Record what was observed and notify affected teams.

## Follow-up

For a user-visible disruption, write a short review focused on the timeline, contributing conditions, impact, and practical follow-up tasks. Assign each task an owner and a due date. The purpose is to improve the service and the process.
