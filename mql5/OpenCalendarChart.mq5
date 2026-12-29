//+------------------------------------------------------------------+
//| OpenCalendarChart.mq5                                            |
//| Opens one extra XAUUSD chart (H4) and brings it to the front, so  |
//| that ExportCalendarEA can be attached to a chart of its own.      |
//| It does nothing else. It contains no trading functions.           |
//+------------------------------------------------------------------+
#property copyright "gold-bot"
#property version   "1.00"
#property strict

void OnStart()
  {
   long chart_id = ChartOpen("XAUUSD", PERIOD_H4);
   if(chart_id == 0)
     {
      Print("OpenCalendarChart: ChartOpen failed, error ", GetLastError());
      return;
     }
   ChartSetInteger(chart_id, CHART_BRING_TO_TOP, true);
   Print("OpenCalendarChart: opened XAUUSD H4 chart, id ", chart_id);
  }
//+------------------------------------------------------------------+
