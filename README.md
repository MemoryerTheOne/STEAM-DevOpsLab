# STEAM recommendation studio

Compare a single correction pass with repeated editing and label-free rollback. The interactive service uses the Beauty epoch-one checkpoint. The dashboard's seven ablations are recorded experiment averages. Changing the switches reruns inference for one history only.

## Run locally

With Docker Compose v2 and Linux containers, run from the repository root.

```sh
docker compose up -d --build --wait
python tests/http_check.py http://localhost:8080/api/ --model
```

Open [Angular](http://localhost:8080) or the local [PHP portal](http://localhost:8081). To stop, run `docker compose down`. Copy `.env.example` to `.env` to override the UI binding and the allowed development origin. The default listener stays on loopback.

| Service | Responsibility |
|---|---|
| ui | Angular served by Nginx. Routes /api/ through PHP. |
| api | PHP on Apache. Reads the CSV and validates requests before invoking the model. |
| model | Internal PyTorch CPU inference. Loads the versioned lightweight weights. |

Use GET for /api/health, /api/summary, /api/csv and /api/results. POST JSON to /api/run. Supported rounds are 1, 2, 3 and 5. Sequence indices run from 0 to 9.

```sh
curl -fsS http://localhost:8080/api/run -H 'Content-Type: application/json' -d '{"dataset":"Beauty","rounds":3,"rollback":true,"rollback_level":"seq","pop_aware":false,"graph_check":false,"seq_idx":0}'
```

The equivalent direct endpoint is `http://localhost:8081/api.php?action=run`. For Angular development with the API and model running, use `cd frontend`, `npm ci`, then `npm start -- --proxy-config proxy.conf.json`. For a browser check, install Playwright in a test environment, run `python -m playwright install chromium`, then `python tests/browser.py`.

## Demonstrate the deployment locally

Open [EC2 simulation and service checks](http://localhost:8080/deployment.html) from the dashboard. The Mumbai region, Ubuntu version, instance type and HTTP rule illustrate the proposed configuration. This page makes three requests to the same application origin. It loads the studio page, counts the recorded experiments through PHP and requests two rounds of Beauty correction. **Run checks** repeats the requests. A failed check appears beside the affected service.

The simulation uses no AWS credentials and makes no AWS API calls. It cannot validate an EC2 instance, security group, IAM role or public URL. The cloud deployment is deferred. Use the separate [EC2 template](infra/ec2.yaml) only when authorized to provision real resources.

## Reproduce the research

Use Python 3.11 in a fresh Linux virtual environment. The historical CUDA dependencies in requirements.txt are separate from this CPU path.

```sh
pip install -r requirements-cpu.txt
python -m unittest discover -s tests -v
python run_experiments.py --lite --out_csv repeat.csv --out_md repeat.md
```

The default lite run uses the first 200 Beauty histories, epoch 1 and three evaluation seeds. Compare ranking metrics against [experiments_results.csv](experiments_results.csv). Runtime varies. The three seeds share one checkpoint. Sports and Yelp have data and full-size weights in Git but no corresponding pilot results. See [the diagnostic report](EMPIRICAL_REPORT.md).

The [IEEE journal draft](paper/main.pdf) reports 200 paired Beauty histories. Its supplementary analysis uses the supplied checkpoint, with no retraining. From the repository root, regenerate the audit and tables with the following commands.

~~~sh
python paper/audit.py
python paper/table.py
cd paper
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
python -m zipfile -c Overleaf.zip main.tex results.tex
~~~

The [paired ranks](paper/paired.csv) use one-based test-file row numbers. The raw column bypasses correction, baseline uses the legacy routine, one uses the constrained single pass and the last two columns compare unchecked iteration with sequence rollback. The [round counts](paper/traces.csv) record operation occurrences. The [position analysis](paper/positions.csv) removes each of twelve interactions from the same 56 corrected histories. Sensitivity values can vary slightly with numerical libraries. The table generator validates seed coverage and checks sampled metrics against paired ranks before writing Tables III through VII.

Upload [Overleaf.zip](paper/Overleaf.zip) with main.tex as the root and pdfLaTeX as the compiler. It includes the diagram and references in the source. The cloud example is a local simulation.

## Monitoring and CI

On a Linux controller with Docker access to this same Compose project, run the following command twice. The second recap should report zero changes on all three services. Package changes disappear when containers are recreated. Rerun after each deployment.

```sh
ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml
```

When running in WSL with Docker Desktop on Windows, append `-e docker_cli=docker.exe` to the playbook command if the Linux Docker socket is unavailable.

The integration workflow calls backend-ci.yml and frontend-ci.yml independently on pushes and pull requests. Both must succeed before the Compose, HTTP, browser and repeated Ansible checks. Configure the stack check as a required check in GitHub branch protection. The CD workflow accepts successful main pushes only. EC2 deployment stays disabled unless ENABLE_EC2_DEPLOY is set to true and AWS_ROLE_ARN is configured.

## EC2 review environment

This creates billable resources. Choose an AWS profile and region, an existing VPC, and a public subnet with internet access. The instance needs anonymous read access to the repository at the tested SHA. Use a reviewed public revision without secrets. The template allows public HTTP on port 80 only. Use this endpoint for public demonstration data only. Add HTTPS before handling sensitive data.

```sh
export AWS_PROFILE=your-profile AWS_REGION=your-region
aws sts get-caller-identity
aws cloudformation deploy --stack-name steam-review --template-file infra/ec2.yaml --capabilities CAPABILITY_IAM --parameter-overrides VpcId=vpc-REPLACE SubnetId=subnet-REPLACE InstanceType=t3.large
bash infra/deploy.sh "$(git rev-parse HEAD)"
```

Cloud-init installs Docker, Compose v2, Ansible and the Systems Manager agent on Ubuntu. The script waits for the agent, checks out the supplied SHA via Run Command, starts the services, runs monitoring and inference checks, and prints the public URL. Rerun with a known good SHA for rollback.

For automated deployments, configure the GitHub production environment with main-only deployment rules. Set repository variables AWS_REGION and AWS_ROLE_ARN, then set ENABLE_EC2_DEPLOY to true only after provisioning and approval. Restrict the AWS OIDC trust to this repository's production environment and the sts.amazonaws.com audience. The role needs CloudFormation DescribeStacks, SSM DescribeInstanceInformation, SendCommand for AWS-RunShellScript and this instance, and GetCommandInvocation. Provision the stack separately with an authorized operator. No static AWS keys are required in GitHub.

When the review is complete, disable CD by clearing the role variable and remove the review stack with `aws cloudformation delete-stack --stack-name steam-review`. This deletes the instance and its root disk.
