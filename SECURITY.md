# Security

Use the default structured mode for model output and untrusted circuit files. Read the [threat model](THREAT_MODEL.md) for platform-specific bounds and residual risks.

Report suspected vulnerabilities privately through GitHub's **Security → Report a vulnerability** on the repository if enabled. Otherwise request a private contact from the maintainer without posting exploit details, transcripts, credentials, or personal information. Include the commit, affected mode, and impact. Rotate exposed credentials immediately.

## Running legacy Python

The native `--mode review` and `--mode predict` commands require `--trusted-legacy-code`. They execute scripts with the invoking account's permissions and deserialize the produced QPY. The `ketwright.agent.solve` and `ketwright.sandbox.run_code` library APIs preserve that historical behavior and require trusted Python or external isolation. The subprocess timeout and reduced environment provide defense in depth.

For offline inspection of an existing legacy candidate, feed it over stdin to a container with no network, host mounts, or credentials. The fixed replay command emits JSON; its results are untrusted diagnostics. Run these Bash commands from the repository root.

~~~bash
docker build -t kitwright:local .
docker run --rm -i --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev,size=32m \
  --log-driver none --cap-drop ALL --security-opt no-new-privileges --pids-limit 32 --memory 768m --cpus 1 \
  --entrypoint python kitwright:local -m ketwright.legacy_replay < candidate.py
~~~

Use a disposable, credential-free VM for hostile candidates, particularly on shared hosts. An end-to-end historical experiment needs an inference backend. Provision a local model inside that VM and restrict its network to loopback while executing generated scripts. Keep QPY loading, transcripts, and review inside the same VM. Do not mount the Docker socket, user directories, SSH agents, or cloud credentials.

## Automated checks

CI runs the original and structured tests, the offline example, Bandit on maintained execution paths, a tracked-source secret scan, and a dependency audit. Avoid transmitting sensitive prompts to a model endpoint. Supply credentials through a secret manager or the current process environment.
