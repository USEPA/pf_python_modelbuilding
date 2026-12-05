pipeline {
	agent any
    options {
        withFolderProperties()
    }
	environment {
        K8S_NAMESPACE = 'models-dev'
		IMAGE_TAG = 'latest'
	}

	stages {
		stage('Setup Environment') {
			steps {
				withCredentials([usernamePassword(credentialsId: 'jenkins', usernameVariable: 'USERNAME', passwordVariable: 'PASSWORD')]) {
					sh "docker login -u $USERNAME -p $PASSWORD $DOCKER_REGISTRY"
				}
			}
		}

		stage('SCM') {
			steps {
				git poll: true, branch: 'main', credentialsId: 'valery_tkachenko', url: 'https://bitbucket.org/scidataexperts/pf_python_model_building.git'
			}
		}

		stage('Capture commit message') {
		    steps {
		        script {
		            env.GIT_COMMIT_MESSAGE = sh(
		                script: 'git log -1 --pretty=%B',
		                returnStdout: true
		            ).trim()
		            env.GIT_COMMIT_SUMMARY = env.GIT_COMMIT_MESSAGE.replaceAll(/\s+/, ' ').take(50)
		            env.GIT_COMMIT_AUTHOR = sh(script: "git log -1 --format='%an <%ae>'", returnStdout: true).trim()
		        }
		    }
		}

        stage('Isolated regression tests') {
            options { timeout(time: 20, unit: 'MINUTES') }
            steps {
                sh '''
                    set -eu
                    mkdir -p test-results
                    rm -f test-results/regression.xml
                    git submodule update --init --recursive model_service_common
                    docker buildx build --builder mybuilder --platform linux/amd64 --load --tag "epa-models-regression:${BUILD_NUMBER}" .
                    docker run --rm --network none --entrypoint python "epa-models-regression:${BUILD_NUMBER}" regression_tests/run.py > test-results/regression.xml
                '''
            }
            post {
                always {
                    script {
                        def results = junit testResults: 'test-results/regression.xml', allowEmptyResults: false
                        currentBuild.description = (currentBuild.description ?: '') +
                            " Regressions: ${results.passCount}/${results.totalCount} passed; ${results.failCount} failed; ${results.skipCount} skipped"
                    }
                    archiveArtifacts artifacts: 'test-results/regression.xml', allowEmptyArchive: false
                    sh 'docker image rm "epa-models-regression:${BUILD_NUMBER}" || true'
                }
            }
        }

		stage('Build API') {
			steps {
				sh "echo 'BUILD_TIMESTAMP = \"$BUILD_TIMESTAMP\"' > ./build_info.py"
				sh "echo BUILD_NUMBER = $BUILD_NUMBER >> ./build_info.py"
				sh "git submodule sync --recursive"
				sh "git submodule update --init --recursive model_service_common"
				sh "docker buildx use mybuilder"
				sh "docker buildx build --platform linux/amd64 --tag ${DOCKER_REGISTRY}/epa/predictor_models:${IMAGE_TAG} --metadata-file .build-metadata.json --push ."
                script {
                    def digest = readJSON(file: '.build-metadata.json', returnPojo: true)['containerimage.digest']
                    if (!(digest instanceof String) || !(digest ==~ /sha256:[0-9a-f]{64}/)) {
                        error('Docker build did not produce a valid image digest')
                    }
                    env.BUILT_IMAGE = "${env.DOCKER_REGISTRY}/epa/predictor_models@${digest}"
                }
			}
		}

		stage('Deploy') {
			steps {
				withKubeConfig([credentialsId: 'k8s', serverUrl: "$K8S_API"]) {
					sh "kubectl set image deployment/predictor-models predictor-models=${BUILT_IMAGE} -n $K8S_NAMESPACE"
					sh "kubectl rollout status deployment predictor-models -n $K8S_NAMESPACE --timeout=10m"
				}
			}
		}

        stage('Legacy experimental route') {
            when { environment name: 'K8S_NAMESPACE', value: 'models-dev' }
            steps {
                withKubeConfig([credentialsId: 'k8s', serverUrl: "$K8S_API"]) {
                    sh 'kubectl apply --namespace models-dev --filename deployment/experimental-dev-ingress.yaml --request-timeout=60s'
                }
            }
        }
	}

	post {
		success {
			script {
			    def commitDiff = 'Unavailable'
			    if (env.GIT_COMMIT_MESSAGE) {
			        try {
			            commitDiff = sh(script: 'git show --first-parent --format= --no-ext-diff --no-color HEAD', returnStdout: true).trim()
			        } catch (Exception ignored) {
			            echo 'Could not read commit diff for email.'
			        }
			    }
			    def commitAuthorHtml = (env.GIT_COMMIT_AUTHOR ?: 'Unavailable').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
			    def commitMessageHtml = (env.GIT_COMMIT_MESSAGE ?: 'Unavailable').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
			    def commitDiffHtml = (commitDiff ?: 'No changes').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
			    emailext (
				    to: "tkachenko.valery@gmail.com",
				    subject: "${currentBuild.result}: ${JOB_NAME} - ${env.GIT_COMMIT_SUMMARY ?: 'Unavailable'}",
				    mimeType: 'text/html',
				    body: """
				        <h2>${env.JOB_NAME}: ${currentBuild.currentResult}</h2>
				        <p>Build ${env.BUILD_NUMBER}: <a href="${env.BUILD_URL}">Open build</a></p>
				        <p><strong>Commit author:</strong> ${commitAuthorHtml}</p>
				        <h3>Commit message</h3>
				        <pre style="font-family:Consolas,Menlo,monospace;white-space:pre-wrap">${commitMessageHtml}</pre>
				        <h3>Commit diff</h3>
				        <pre style="font-family:Consolas,Menlo,monospace;font-size:12px;line-height:1.4;white-space:pre;overflow-x:auto;background:#f6f8fa;padding:12px;border:1px solid #ddd">${commitDiffHtml}</pre>
				    """.stripIndent().trim(),
				    attachLog: true,
			    )
			}
		}
		failure {
			script {
			    def commitDiff = 'Unavailable'
			    if (env.GIT_COMMIT_MESSAGE) {
			        try {
			            commitDiff = sh(script: 'git show --first-parent --format= --no-ext-diff --no-color HEAD', returnStdout: true).trim()
			        } catch (Exception ignored) {
			            echo 'Could not read commit diff for email.'
			        }
			    }
			    def commitAuthorHtml = (env.GIT_COMMIT_AUTHOR ?: 'Unavailable').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
			    def commitMessageHtml = (env.GIT_COMMIT_MESSAGE ?: 'Unavailable').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
			    def commitDiffHtml = (commitDiff ?: 'No changes').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
			    emailext (
				    to: "tkachenko.valery@gmail.com",
				    recipientProviders: [
					    [$class: 'RequesterRecipientProvider'],
					    [$class: 'CulpritsRecipientProvider']
				    ],
				    subject: "${currentBuild.result}: ${JOB_NAME} - ${env.GIT_COMMIT_SUMMARY ?: 'Unavailable'}",
				    mimeType: 'text/html',
				    body: """
				        <h2>${env.JOB_NAME}: ${currentBuild.currentResult}</h2>
				        <p>Build ${env.BUILD_NUMBER}: <a href="${env.BUILD_URL}">Open build</a></p>
				        <p><strong>Commit author:</strong> ${commitAuthorHtml}</p>
				        <h3>Commit message</h3>
				        <pre style="font-family:Consolas,Menlo,monospace;white-space:pre-wrap">${commitMessageHtml}</pre>
				        <h3>Commit diff</h3>
				        <pre style="font-family:Consolas,Menlo,monospace;font-size:12px;line-height:1.4;white-space:pre;overflow-x:auto;background:#f6f8fa;padding:12px;border:1px solid #ddd">${commitDiffHtml}</pre>
				    """.stripIndent().trim(),
				    attachLog: true,
			    )
			}
		}
	}
}
