# icetray for the i3 chain (same build as jbook's I3_SIREN: cvmfs py3-v4.3.0, icetray v1.11.1) + project-local awkward/pyarrow.
export COINC=/n/home02/aburgosmondejar/IceCube/Antikt/coinc_siren
export ICETRAY_SHELL=/cvmfs/icecube.opensciencegrid.org/py3-v4.3.0/RHEL_7_x86_64/metaprojects/icetray/v1.11.1/env-shell.sh
export PYTHONPATH=$COINC/pydeps:$COINC/i3siren:${PYTHONPATH:-}
