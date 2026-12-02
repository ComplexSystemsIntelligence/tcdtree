Dashboard
=========

.. code-block:: bash

   pip install "tcdtree[dashboard]"
   tcdtree dashboard

The dashboard opens in the browser. In the sidebar choose the data — the synthetic key-task
process, the path-dependent processes H and P, the PBC clinical data, OULAD (downloaded once) or
your own event log — and set the significance level, the split levels per stage, the node and
child sizes and the alarm threshold, in warning or hazard mode.

* **Data and risk sets** — objects at risk, events and departures at every decision time.
* **The tree** — the staged tree with its bands, the rule listing, and downloads of the TikZ
  picture, the JSON description and the rules; in hazard mode the survival along every path.
* **Policies compared** — the reference policies on the test objects with timely sensitivity,
  precision and workload, and the fate of the events.
* **Follow an object** — every test an object answered and the decision it received.

An uploaded event log is a CSV file with one row per record and the columns
``id, time, variable, value, exit_time, event`` (``exit_time`` empty while the object is under
observation, ``event`` 1 for the event of interest); the decision times and the horizon are
entered in the sidebar.
